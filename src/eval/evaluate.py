"""Run a RAGAS evaluation over the pipeline and write an analysis report."""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
import warnings
from collections.abc import Collection, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.eval.checkpoint import (
    append_checkpoint,
    checkpoint_path_for,
    checkpoint_run_name,
    load_checkpoint,
    result_from_checkpoint,
    validate_checkpoint_samples,
)
from src.eval.citation_eval import (
    OpenRouterCitationVerifier,
    evaluate_response_citations,
    score_citation_validity,
)
from src.eval.console import RunTracker, reapply_eval_logging, render_run_header
from src.eval.dataset import load_dataset
from src.eval.models import (
    ALL_METRIC_NAMES,
    CITATION_ENTAILMENT_METRIC_NAMES,
    CITATION_METRIC_NAMES,
    CITATION_VALIDITY_METRIC,
    DEFAULT_OCR_CACHE_DIR,
    RAGAS_METRIC_NAMES,
    SINGLE_TURN_METRIC_CHOICES,
    SINGLE_TURN_METRIC_NAMES,
    DatasetSample,
    EvaluationConfig,
    OpenRouterSettings,
    RunContext,
    SampleResult,
    is_default_reports_dir,
    resolve_output_dir,
)
from src.eval.openrouter import (
    InsufficientCreditsError,
    OpenRouterClient,
    OpenRouterEmbeddings,
    OpenRouterRagasLLM,
    Usage,
    is_insufficient_credits_text,
    ragas_extra_body,
)
from src.eval.pipeline import LivePipeline, apply_fixtures, load_fixtures, strip_citations
from src.eval.reporting import build_report, write_report
from src.eval.retrieval_recall import load_ocr_sources, score_passage_recall

logger = logging.getLogger(__name__)

_NON_METRIC_COLUMNS = {
    "user_input",
    "retrieved_contexts",
    "reference_contexts",
    "retrieved_context_ids",
    "reference_context_ids",
    "response",
    "multi_responses",
    "reference",
    "rubrics",
    "persona_name",
    "query_style",
    "query_length",
}


async def run_evaluation(
    config: EvaluationConfig,
    *,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Evaluate one dataset with bounded concurrency, checkpointing, fail-fast 402/403, and resume."""
    if config.concurrency < 1:
        raise ValueError(f"concurrency must be at least 1, got {config.concurrency}")

    started_at = datetime.now(UTC)
    started = time.perf_counter()

    from src.config import get_settings

    settings = get_settings()
    samples = load_dataset(config.dataset_path)
    selected_metrics = resolve_metrics(
        config.metrics,
        include_passage_recall=config.ocr_cache_dir is not None,
    )
    ragas_metric_names = {name for name in selected_metrics if name in RAGAS_METRIC_NAMES}
    selected_citation_metrics = tuple(
        name for name in selected_metrics if name in CITATION_METRIC_NAMES
    )
    wants_citation = bool(selected_citation_metrics)
    wants_citation_entailment = any(
        name in CITATION_ENTAILMENT_METRIC_NAMES for name in selected_citation_metrics
    )
    needs_ragas = bool(ragas_metric_names)
    needs_responses = needs_ragas or wants_citation
    wants_passage_recall = "passage_recall" in selected_metrics
    ocr_sources = (
        load_ocr_sources(
            config.ocr_cache_dir or DEFAULT_OCR_CACHE_DIR, corpus_path=config.corpus_path
        )
        if wants_passage_recall
        else {}
    )

    resolved_name = _resolve_run_name(config, started_at)
    resolved_output_dir = (
        config.resume_from.parent
        if config.resume_from is not None and is_default_reports_dir(config.output_dir)
        else config.output_dir
    )
    resolved_output_dir = resolve_output_dir(
        resolved_output_dir,
        dataset_name=config.dataset_path.stem,
        strategy=settings.RETRIEVAL_STRATEGY,
    )
    resolved_config = replace(config, output_dir=resolved_output_dir, run_name=resolved_name)
    checkpoint_path = checkpoint_path_for(resolved_config.output_dir, resolved_name)

    resumed_records: dict[str, dict[str, Any]] = {}
    usage = Usage()
    if config.resume_from is not None:
        resumed_records, loaded_usage = load_checkpoint(config.resume_from)
        validate_checkpoint_samples(resumed_records, samples)
        usage = Usage.from_dict(loaded_usage)
        _seed_checkpoint_if_needed(
            config.resume_from, checkpoint_path, samples, resumed_records, usage
        )
        logger.info(
            "Resuming %s: %d sample(s) loaded from %s",
            resolved_name,
            len(resumed_records),
            config.resume_from,
        )

    if config.mode == "live":
        collection, points, manifest = _index_info(settings, require_nonempty=True)
    else:
        collection, points, manifest = "", None, None

    fixture_results: dict[str, SampleResult] = {}
    if config.mode == "fixture":
        fixtures = load_fixtures(config.fixture_path) if config.fixture_path else {}
        fixture_results = {result.sample.id: result for result in apply_fixtures(samples, fixtures)}

    client: OpenRouterClient | None = None
    judge: OpenRouterRagasLLM | None = None
    embeddings: OpenRouterEmbeddings | None = None
    citation_verifier: OpenRouterCitationVerifier | None = None
    needs_judge_client = needs_ragas or wants_citation_entailment
    if needs_judge_client or config.mode == "live":
        client = OpenRouterClient(
            config.openrouter or default_openrouter_settings(),
            usage,
            stop_event=stop_event,
        )
    ragas_judge_model = settings.RAGAS_LLM_MODEL or settings.LLM_MODEL
    citation_judge_model = settings.CITATION_LLM_MODEL or ragas_judge_model
    if needs_ragas and wants_citation_entailment:
        judge_model = (
            ragas_judge_model
            if citation_judge_model == ragas_judge_model
            else f"{ragas_judge_model} (citation: {citation_judge_model})"
        )
    elif needs_ragas:
        judge_model = ragas_judge_model
    elif wants_citation_entailment:
        judge_model = citation_judge_model
    else:
        judge_model = "none (deterministic)"
    embedding_model = (
        (settings.RAGAS_EMBEDDING_MODEL or settings.EMBEDDING_MODEL)
        if (needs_ragas or config.mode == "live")
        else "none"
    )
    if needs_ragas and client is not None:
        judge = OpenRouterRagasLLM(client, ragas_judge_model, extra_body=ragas_extra_body("llm"))
        embeddings = OpenRouterEmbeddings(
            client, embedding_model, extra_body=ragas_extra_body("embedding")
        )
    if wants_citation_entailment and client is not None:
        citation_verifier = OpenRouterCitationVerifier(
            client, citation_judge_model, extra_body=ragas_extra_body("llm")
        )

    needs_live_pipeline = config.mode == "live" and any(
        sample.id not in resumed_records for sample in samples
    )
    live_pipeline = (
        LivePipeline(
            usage=usage,
            on_credits_exhausted=client.mark_credits_exhausted if client is not None else None,
            **({} if needs_responses else {"generate_responses": False}),
        )
        if needs_live_pipeline
        else None
    )
    if live_pipeline is not None:
        live_pipeline.initialize()
        reapply_eval_logging()

    pipeline_model = settings.LLM_MODEL if (config.mode == "live" and needs_responses) else "none"
    resumed_scored = sum(
        1
        for sample in samples
        if _is_cached_sample_complete(
            resumed_records.get(sample.id),
            selected_citation_metrics=selected_citation_metrics,
            wants_citation_entailment=wants_citation_entailment,
        )
    )
    render_run_header(
        title="Evaluation",
        run_name=resolved_name,
        dataset_label=f"{config.dataset_path.name} ({len(samples)} samples)",
        mode=config.mode,
        strategy=settings.RETRIEVAL_STRATEGY,
        top_k=settings.RETRIEVAL_TOP_K,
        metrics=selected_metrics,
        judge_model=judge_model,
        pipeline_model=pipeline_model,
        concurrency=config.concurrency,
        output_dir=resolved_output_dir,
        resumed_count=resumed_scored,
        total_count=len(samples),
    )

    completed_by_id: dict[str, SampleResult] = {}
    pending: list[DatasetSample] = []
    with RunTracker(len(samples), "evaluate", usage=usage) as tracker:
        for sample in samples:
            cached = resumed_records.get(sample.id)
            if _is_cached_sample_complete(
                cached,
                selected_citation_metrics=selected_citation_metrics,
                wants_citation_entailment=wants_citation_entailment,
            ):
                assert cached is not None
                resumed_result = result_from_checkpoint(sample, cached)
                completed_by_id[sample.id] = resumed_result
                tracker.record_sample(resumed_result, resumed=True)
            else:
                pending.append(sample)

        worker_count = min(config.concurrency, len(pending))
        if worker_count:
            logger.debug(
                "Evaluating %d sample(s) with concurrency=%d metrics=%s",
                len(pending),
                worker_count,
                ",".join(selected_metrics),
            )
        pending_iter = iter(pending)

        async def _worker() -> None:
            for sample in pending_iter:
                if client is not None and client.credits_exhausted is not None:
                    return
                if stop_event is not None and stop_event.is_set():
                    return

                sample_started = time.perf_counter()
                cached = resumed_records.get(sample.id)
                if cached is not None:
                    result = result_from_checkpoint(sample, cached)
                elif live_pipeline is not None:
                    result = await live_pipeline.run_one(sample)
                    if client is not None and (
                        client.credits_exhausted is not None
                        or is_insufficient_credits_text(result.failures.get("pipeline", ""))
                    ):
                        reason = client.credits_exhausted or result.failures["pipeline"]
                        client.mark_credits_exhausted(reason)
                        return
                    if "pipeline" not in result.failures:
                        append_checkpoint(
                            checkpoint_path, result, scored=False, usage=usage.as_dict()
                        )
                    if stop_event is not None and stop_event.is_set():
                        return
                else:
                    result = fixture_results[sample.id]

                # Fresh metric objects per sample prevent RAGAS's finally-block from clearing
                # metric.llm while another concurrent evaluation is still in flight.
                sample_metrics = (
                    _applicable_metrics(sample, build_metrics(ragas_metric_names))
                    if needs_ragas
                    else []
                )
                if cached is not None and "pipeline" not in result.failures:
                    sample_metrics = [
                        metric
                        for metric in sample_metrics
                        if _metric_column_name(metric) not in result.scores
                    ]
                if "pipeline" in result.failures:
                    for metric in sample_metrics:
                        result.failures[_metric_column_name(metric)] = (
                            "Skipped due to pipeline failure"
                        )
                    if wants_passage_recall:
                        result.failures["passage_recall"] = "Skipped due to pipeline failure"
                    for metric_name in selected_citation_metrics:
                        result.failures[metric_name] = "Skipped due to pipeline failure"
                    append_checkpoint(checkpoint_path, result, scored=True, usage=usage.as_dict())
                    completed_by_id[sample.id] = result
                    tracker.record_sample(result, elapsed=time.perf_counter() - sample_started)
                    continue

                if wants_passage_recall and (
                    cached is None or "passage_recall" not in result.scores
                ):
                    pr_score, pr_failure = score_passage_recall(
                        sample,
                        result.retrieved_contexts,
                        result.retrieved_chunks,
                        ocr_sources,
                    )
                    if pr_failure is not None:
                        result.failures["passage_recall"] = pr_failure
                    elif pr_score is not None:
                        result.failures.pop("passage_recall", None)
                        result.scores["passage_recall"] = pr_score

                if selected_citation_metrics and _needs_citation_scoring(
                    result,
                    selected_citation_metrics=selected_citation_metrics,
                    wants_entailment=wants_citation_entailment,
                ):
                    aborted = await _score_sample_citations(
                        result,
                        selected_citation_metrics=selected_citation_metrics,
                        wants_entailment=wants_citation_entailment,
                        verifier=citation_verifier,
                        client=client,
                    )
                    if aborted:
                        return

                if sample_metrics:
                    assert judge is not None and embeddings is not None
                    await _score_sample(result, sample_metrics, judge, embeddings)
                    if client is not None and client.credits_exhausted is not None:
                        logger.error(
                            "Stopping evaluation: OpenRouter credits exhausted (%s)",
                            client.credits_exhausted,
                        )
                        return
                    if client is not None and client.interrupted:
                        return

                append_checkpoint(checkpoint_path, result, scored=True, usage=usage.as_dict())
                completed_by_id[sample.id] = result
                tracker.record_sample(result, elapsed=time.perf_counter() - sample_started)

                if stop_event is not None and stop_event.is_set():
                    return

        if worker_count:
            await asyncio.gather(*(_worker() for _ in range(worker_count)))

    completed = [completed_by_id[sample.id] for sample in samples if sample.id in completed_by_id]
    if client is not None and client.credits_exhausted is not None:
        status, stop_reason = "insufficient_credits", client.credits_exhausted
    elif stop_event is not None and stop_event.is_set() and len(completed) < len(samples):
        status, stop_reason = "interrupted", "Interrupted by user"
    else:
        status, stop_reason = "completed", None

    keep_checkpoint: Path | None = None
    if status == "completed":
        if checkpoint_path.exists():
            checkpoint_path.unlink()
    elif checkpoint_path.exists():
        keep_checkpoint = checkpoint_path

    context = RunContext(
        strategy=settings.RETRIEVAL_STRATEGY,
        top_k=settings.RETRIEVAL_TOP_K,
        judge_model=judge_model,
        embedding_model=embedding_model,
        pipeline_model=settings.LLM_MODEL
        if (config.mode == "live" and needs_responses)
        else "none",
        started_at=started_at,
        duration_seconds=time.perf_counter() - started,
        collection=collection,
        index_points=points,
        index_manifest=manifest,
        status=status,
        total_samples=len(samples),
        stop_reason=stop_reason,
    )
    report = build_report(resolved_config, completed, usage.as_dict(), context)
    write_report(report, resolved_config, checkpoint_path=keep_checkpoint)
    return report


def default_openrouter_settings() -> OpenRouterSettings:
    """Build transport settings from the application configuration."""
    from src.config import get_settings

    settings = get_settings()
    api_key = settings.OPENROUTER_API_KEY or settings.OPENAI_API_KEY
    if not api_key:
        raise ValueError("OPENAI_API_KEY or OPENROUTER_API_KEY is required for evaluation")
    return OpenRouterSettings(api_key=api_key, base_url=settings.OPENAI_BASE_URL)


def resolve_metrics(
    selected: Sequence[str] | None,
    *,
    include_passage_recall: bool,
) -> tuple[str, ...]:
    """Expand metric selectors (`ragas`, `all`, `citation`, or individual names) into canonical names."""
    if not selected:
        return ALL_METRIC_NAMES if include_passage_recall else RAGAS_METRIC_NAMES

    resolved: list[str] = []
    for raw in selected:
        if raw == "all":
            candidates = ALL_METRIC_NAMES
        elif raw == "ragas":
            candidates = RAGAS_METRIC_NAMES
        elif raw == "citation":
            candidates = CITATION_METRIC_NAMES
        elif raw == "citation_entailment":
            candidates = CITATION_ENTAILMENT_METRIC_NAMES
        elif raw in SINGLE_TURN_METRIC_NAMES:
            candidates = (raw,)
        else:
            raise ValueError(
                f"Unknown metric {raw!r}; choose from {', '.join(SINGLE_TURN_METRIC_CHOICES)}"
            )
        for name in candidates:
            if name not in resolved:
                resolved.append(name)
    return tuple(resolved)


def _is_cached_sample_complete(
    cached: dict[str, Any] | None,
    *,
    selected_citation_metrics: tuple[str, ...],
    wants_citation_entailment: bool,
) -> bool:
    if cached is None or not cached.get("scored"):
        return False
    if not selected_citation_metrics:
        return True
    scores = cached.get("scores") or {}
    skipped = cached.get("skipped") or {}
    if any(m not in scores and m not in skipped for m in selected_citation_metrics):
        return False
    if wants_citation_entailment:
        audit = cached.get("citation_audit")
        if not isinstance(audit, dict):
            return False
    return True


def _needs_citation_scoring(
    result: SampleResult,
    *,
    selected_citation_metrics: tuple[str, ...],
    wants_entailment: bool,
) -> bool:
    if any(m not in result.scores and m not in result.skipped for m in selected_citation_metrics):
        return True
    return wants_entailment and result.citation_audit is None


async def _score_sample_citations(
    result: SampleResult,
    *,
    selected_citation_metrics: tuple[str, ...],
    wants_entailment: bool,
    verifier: OpenRouterCitationVerifier | None,
    client: OpenRouterClient | None,
) -> bool:
    """Evaluate citation metrics for one sample; returns True when the run should abort."""
    raw_answerable = result.sample.metadata.get("answerable")
    answerable = raw_answerable if isinstance(raw_answerable, bool) else None
    try:
        outcome = await evaluate_response_citations(
            result.response,
            result.retrieved_contexts,
            verifier,
            answerable=answerable,
            compute_entailment=wants_entailment,
        )
    except InsufficientCreditsError:
        logger.error(
            "Stopping evaluation: OpenRouter credits exhausted (%s)",
            client.credits_exhausted if client is not None else "credits exhausted",
        )
        return True
    except InterruptedError:
        return True
    except Exception as exc:
        if client is not None and client.credits_exhausted is not None:
            return True
        if client is not None and client.interrupted:
            return True
        if CITATION_VALIDITY_METRIC in selected_citation_metrics:
            validity = score_citation_validity(
                result.response, result.retrieved_contexts, answerable=answerable
            )
            if validity.score is not None:
                result.failures.pop(CITATION_VALIDITY_METRIC, None)
                result.skipped.pop(CITATION_VALIDITY_METRIC, None)
                result.scores[CITATION_VALIDITY_METRIC] = validity.score
            elif validity.skip_reason is not None:
                result.failures.pop(CITATION_VALIDITY_METRIC, None)
                result.skipped[CITATION_VALIDITY_METRIC] = validity.skip_reason
        for metric_name in selected_citation_metrics:
            if metric_name == CITATION_VALIDITY_METRIC:
                continue
            result.failures[metric_name] = str(exc)
        return False

    for metric_name in selected_citation_metrics:
        if metric_name in outcome.scores:
            result.failures.pop(metric_name, None)
            result.skipped.pop(metric_name, None)
            result.scores[metric_name] = outcome.scores[metric_name]
        elif metric_name in outcome.skipped:
            result.failures.pop(metric_name, None)
            result.skipped[metric_name] = outcome.skipped[metric_name]
        elif metric_name in outcome.failures:
            result.failures[metric_name] = outcome.failures[metric_name]
    result.citation_audit = outcome.audit
    return bool(client is not None and (client.credits_exhausted is not None or client.interrupted))


def build_metrics(names: Collection[str] | None = None) -> list[Any]:
    """Return requested RAGAS metrics whose fields the testset provides."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas.metrics import (  # type: ignore[import-untyped]
            ContextRecall,
            FactualCorrectness,
            Faithfulness,
        )

    all_metrics = (
        ("faithfulness", Faithfulness(max_retries=3)),
        ("context_recall", ContextRecall(max_retries=3)),
        ("factual_correctness", FactualCorrectness(mode="f1", atomicity="low", coverage="high")),
    )
    if names is None:
        return [metric for _, metric in all_metrics]
    return [metric for name, metric in all_metrics if name in names]


def _applicable_metrics(sample: DatasetSample, metrics: list[Any]) -> list[Any]:
    if sample.metadata.get("answerable") is False:
        return [metric for metric in metrics if getattr(metric, "name", "") != "context_recall"]
    return metrics


def _resolve_run_name(config: EvaluationConfig, started_at: datetime) -> str:
    if config.run_name:
        return config.run_name
    if config.resume_from is not None:
        return checkpoint_run_name(config.resume_from)
    return f"{started_at:%Y%m%d_%H%M%S}_{config.dataset_path.stem}"


def _seed_checkpoint_if_needed(
    source: Path,
    target: Path,
    samples: list[DatasetSample],
    records: dict[str, dict[str, Any]],
    usage: Usage,
) -> None:
    if source.resolve() == target.resolve():
        return
    usage_dict = usage.as_dict()
    for sample in samples:
        record = records.get(sample.id)
        if record is None:
            continue
        append_checkpoint(
            target,
            result_from_checkpoint(sample, record),
            scored=bool(record.get("scored")),
            usage=usage_dict,
        )


async def _score_sample(
    result: SampleResult,
    metrics: list[Any],
    judge: OpenRouterRagasLLM,
    embeddings: OpenRouterEmbeddings,
) -> list[str]:
    if not metrics:
        return []
    cleaned_response = strip_citations(result.response)
    if not cleaned_response:
        columns = [_metric_column_name(metric) for metric in metrics]
        for column in columns:
            result.failures[column] = "Empty response"
        return columns

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas import EvaluationDataset, SingleTurnSample, aevaluate

    dataset = EvaluationDataset(
        samples=[
            SingleTurnSample(
                user_input=result.sample.user_input,
                retrieved_contexts=result.retrieved_contexts,
                response=cleaned_response,
                reference=result.sample.reference,
                reference_contexts=list(result.sample.reference_contexts),
            )
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        outcome = await aevaluate(
            dataset=dataset,
            metrics=metrics,
            llm=judge,
            embeddings=embeddings,
            show_progress=False,
            raise_exceptions=False,
        )

    frame = outcome.to_pandas()
    if len(frame) != 1:
        raise RuntimeError(f"RAGAS returned {len(frame)} score rows for 1 sample")
    _verify_row_order([result], frame)
    return _apply_scores([result], frame)


def _metric_column_name(metric: Any) -> str:
    mode = getattr(metric, "mode", None)
    return f"{metric.name}(mode={mode})" if mode is not None else str(metric.name)


def _verify_row_order(results: list[SampleResult], frame: Any) -> None:
    """Refuse to attribute scores if RAGAS ever returns rows out of dataset order."""
    if "user_input" not in frame.columns:
        return
    for position, result in enumerate(results):
        if frame.iloc[position]["user_input"] != result.sample.user_input:
            raise RuntimeError(
                f"RAGAS score rows are out of order at position {position}; "
                "refusing to attribute scores to the wrong sample"
            )


def _apply_scores(results: list[SampleResult], frame: Any) -> list[str]:
    metric_columns = [column for column in frame.columns if column not in _NON_METRIC_COLUMNS]
    for position, result in enumerate(results):
        row = frame.iloc[position]
        for column in metric_columns:
            score = _as_score(row[column])
            if score is None:
                result.failures[column] = "RAGAS returned no score"
            else:
                result.failures.pop(column, None)
                result.scores[column] = round(score, 4)
    return metric_columns


def _as_score(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(numeric) else numeric


def _index_info(settings: Any, *, require_nonempty: bool) -> tuple[str, int | None, str | None]:
    """Return the collection used for this run, its point count, and its manifest."""
    from src.clients.qdrant import get_qdrant_client

    collection = settings.QDRANT_COLLECTION_NAME
    client = get_qdrant_client()
    if not client.collection_exists(collection):
        raise RuntimeError(
            f"Qdrant collection {collection!r} does not exist; build the index first"
        )
    points = client.get_collection(collection).points_count or 0
    if require_nonempty and points == 0:
        raise RuntimeError(f"Qdrant collection {collection!r} is empty; build the index first")
    manifest_path = Path("data/processed/index_manifests") / f"{collection}.json"
    manifest = str(manifest_path) if manifest_path.is_file() else None
    return collection, points, manifest
