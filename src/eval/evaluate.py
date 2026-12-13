"""Run a RAGAS evaluation over the pipeline and write an analysis report."""

from __future__ import annotations

import logging
import math
import threading
import time
import warnings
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
from src.eval.dataset import load_dataset
from src.eval.models import (
    DatasetSample,
    EvaluationConfig,
    OpenRouterSettings,
    RunContext,
    SampleResult,
)
from src.eval.openrouter import (
    OpenRouterClient,
    OpenRouterEmbeddings,
    OpenRouterRagasLLM,
    Usage,
    is_insufficient_credits_text,
    ragas_extra_body,
)
from src.eval.pipeline import LivePipeline, apply_fixtures, load_fixtures, strip_citations
from src.eval.progress import Progress
from src.eval.reporting import build_report, write_report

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
    """Evaluate one dataset sample by sample with checkpointing, fail-fast 402, and resume."""
    started_at = datetime.now(UTC)
    started = time.perf_counter()

    samples = load_dataset(config.dataset_path)
    resolved_name = _resolve_run_name(config, started_at)
    resolved_config = replace(config, run_name=resolved_name)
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

    from src.config import get_settings

    settings = get_settings()
    if config.mode == "live":
        collection, points, manifest = _index_info(settings, require_nonempty=True)
    else:
        collection, points, manifest = "", None, None

    fixture_results: dict[str, SampleResult] = {}
    if config.mode == "fixture":
        fixtures = load_fixtures(config.fixture_path) if config.fixture_path else {}
        fixture_results = {result.sample.id: result for result in apply_fixtures(samples, fixtures)}

    client = OpenRouterClient(
        config.openrouter or default_openrouter_settings(),
        usage,
        stop_event=stop_event,
    )
    judge_model = settings.RAGAS_LLM_MODEL or settings.LLM_MODEL
    embedding_model = settings.RAGAS_EMBEDDING_MODEL or settings.EMBEDDING_MODEL
    metrics = build_metrics()
    expected_metric_columns = [_metric_column_name(metric) for metric in metrics]
    judge = OpenRouterRagasLLM(client, judge_model, extra_body=ragas_extra_body("llm"))
    embeddings = OpenRouterEmbeddings(
        client, embedding_model, extra_body=ragas_extra_body("embedding")
    )

    live_pipeline = (
        LivePipeline(usage=usage, on_credits_exhausted=client.mark_credits_exhausted)
        if config.mode == "live"
        else None
    )
    if live_pipeline is not None and any(sample.id not in resumed_records for sample in samples):
        live_pipeline.initialize()

    completed: list[SampleResult] = []
    status = "completed"
    stop_reason: str | None = None
    progress = Progress(len(samples), "evaluate")

    for sample in samples:
        cached = resumed_records.get(sample.id)
        if cached is not None and cached.get("scored"):
            completed.append(result_from_checkpoint(sample, cached))
            progress.advance(f"{sample.id} (resumed)")
            continue

        if client.credits_exhausted is not None:
            status, stop_reason = "insufficient_credits", client.credits_exhausted
            break
        if stop_event is not None and stop_event.is_set():
            status, stop_reason = "interrupted", "Interrupted by user"
            break

        if cached is not None:
            result = result_from_checkpoint(sample, cached)
        elif live_pipeline is not None:
            result = await live_pipeline.run_one(sample)
            if client.credits_exhausted is not None or is_insufficient_credits_text(
                result.failures.get("pipeline", "")
            ):
                reason = client.credits_exhausted or result.failures["pipeline"]
                client.mark_credits_exhausted(reason)
                status, stop_reason = "insufficient_credits", reason
                break
            if "pipeline" not in result.failures:
                append_checkpoint(checkpoint_path, result, scored=False, usage=usage.as_dict())
            if stop_event is not None and stop_event.is_set():
                status, stop_reason = "interrupted", "Interrupted by user"
                break
        else:
            result = fixture_results[sample.id]

        if "pipeline" in result.failures:
            for column in expected_metric_columns:
                result.failures[column] = "Skipped due to pipeline failure"
            append_checkpoint(checkpoint_path, result, scored=True, usage=usage.as_dict())
            completed.append(result)
            progress.advance(sample.id)
            continue

        await _score_sample(result, metrics, judge, embeddings)
        if client.credits_exhausted is not None:
            status, stop_reason = "insufficient_credits", client.credits_exhausted
            logger.error("Stopping evaluation: OpenRouter credits exhausted (%s)", stop_reason)
            break
        if client.interrupted:
            status, stop_reason = "interrupted", "Interrupted by user"
            break

        append_checkpoint(checkpoint_path, result, scored=True, usage=usage.as_dict())
        completed.append(result)
        progress.advance(sample.id)

        if stop_event is not None and stop_event.is_set():
            status, stop_reason = "interrupted", "Interrupted by user"
            break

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
        pipeline_model=settings.LLM_MODEL,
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
    _log_summary(report)
    return report


def default_openrouter_settings() -> OpenRouterSettings:
    """Build transport settings from the application configuration."""
    from src.config import get_settings

    settings = get_settings()
    api_key = settings.OPENROUTER_API_KEY or settings.OPENAI_API_KEY
    if not api_key:
        raise ValueError("OPENAI_API_KEY or OPENROUTER_API_KEY is required for evaluation")
    return OpenRouterSettings(api_key=api_key, base_url=settings.OPENAI_BASE_URL)


def build_metrics() -> list[Any]:
    """Return the three RAGAS metrics whose fields the testset provides.

    Faithfulness keeps a parse-retry budget for malformed judge output.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas.metrics import (  # type: ignore[import-untyped]
            ContextRecall,
            FactualCorrectness,
            Faithfulness,
        )

    return [
        Faithfulness(max_retries=3),
        ContextRecall(),
        FactualCorrectness(mode="f1"),
    ]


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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas import EvaluationDataset, SingleTurnSample, aevaluate

    dataset = EvaluationDataset(
        samples=[
            SingleTurnSample(
                user_input=result.sample.user_input,
                retrieved_contexts=result.retrieved_contexts,
                response=strip_citations(result.response),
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


def _log_summary(report: dict[str, Any]) -> None:
    metrics = report["aggregate"]["metrics"]
    summary = " | ".join(
        f"{metric}={entry['mean']:.3f} ({entry['scored']} scored)"
        if entry["mean"] is not None
        else f"{metric}=n/a ({entry['scored']} scored)"
        for metric, entry in metrics.items()
    )
    logger.info("Aggregate scores: %s", summary or "none")
    logger.info("Usage: %s", report["usage"])
