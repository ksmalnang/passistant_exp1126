"""Run multi-turn RAGAS evaluation over conversations and write analysis reports."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import warnings
from collections.abc import Collection
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.eval.checkpoint import checkpoint_path_for, checkpoint_run_name
from src.eval.citation_eval import (
    OpenRouterCitationVerifier,
    evaluate_response_citations,
    score_citation_validity,
)
from src.eval.console import RunTracker, reapply_eval_logging, render_run_header
from src.eval.evaluate import (
    _NON_METRIC_COLUMNS as _BASE_NON_METRIC_COLUMNS,
)
from src.eval.evaluate import (
    _as_score,
    _index_info,
    _metric_column_name,
    build_metrics,
    default_openrouter_settings,
)
from src.eval.models import (
    CITATION_ENTAILMENT_METRIC_NAMES,
    CITATION_METRIC_NAMES,
    CITATION_VALIDITY_METRIC,
    DEFAULT_OCR_CACHE_DIR,
    DatasetSample,
    RunContext,
    is_default_reports_dir,
    resolve_output_dir,
)
from src.eval.multiturn.checkpoint import (
    append_multiturn_checkpoint,
    conversation_result_from_checkpoint,
    load_multiturn_checkpoint,
    validate_multiturn_checkpoint,
)
from src.eval.multiturn.dataset import load_multiturn_dataset
from src.eval.multiturn.models import (
    ALL_MULTITURN_RAGAS_METRIC_NAMES,
    CONVERSATION_METRIC_COLUMNS,
    CONVERSATION_RAGAS_METRIC_NAMES,
    EXPLICIT_GOAL_ACCURACY_METRIC_NAMES,
    TURN_METRIC_COLUMNS,
    TURN_RAGAS_METRIC_NAMES,
    ConversationResult,
    ConversationSample,
    MultiTurnEvaluationConfig,
    TurnResult,
    is_non_evaluative_turn,
    resolve_multiturn_metrics,
)
from src.eval.multiturn.pipeline import (
    UPSTREAM_FAILURE_REASON,
    MultiTurnLivePipeline,
    apply_multiturn_fixtures,
    build_turn_judge_input,
    load_multiturn_fixtures,
)
from src.eval.multiturn.reporting import build_multiturn_report, write_multiturn_report
from src.eval.openrouter import (
    InsufficientCreditsError,
    OpenRouterClient,
    OpenRouterEmbeddings,
    OpenRouterRagasLLM,
    Usage,
    is_insufficient_credits_text,
    ragas_extra_body,
)
from src.eval.pipeline import strip_citations
from src.eval.retrieval_recall import load_ocr_sources, score_passage_recall

logger = logging.getLogger(__name__)

_NON_METRIC_COLUMNS = _BASE_NON_METRIC_COLUMNS | {
    "reference_topics",
    "reference_tool_calls",
}
_CONVERSATION_SELECTOR_NAMES = (
    *CONVERSATION_RAGAS_METRIC_NAMES,
    *EXPLICIT_GOAL_ACCURACY_METRIC_NAMES,
)


async def run_multiturn_evaluation(
    config: MultiTurnEvaluationConfig,
    *,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Evaluate a multi-turn dataset with per-conversation concurrency, checkpointing, and resume."""
    if config.concurrency < 1:
        raise ValueError(f"concurrency must be at least 1, got {config.concurrency}")

    started_at = datetime.now(UTC)
    started = time.perf_counter()

    from src.config import get_settings

    settings = get_settings()
    conversations = load_multiturn_dataset(config.dataset_path)
    selected_metrics = resolve_multiturn_metrics(
        config.metrics,
        include_passage_recall=config.ocr_cache_dir is not None,
    )
    selected_turn_metrics = tuple(m for m in selected_metrics if m in TURN_METRIC_COLUMNS)
    selected_conv_metrics = tuple(m for m in selected_metrics if m in CONVERSATION_METRIC_COLUMNS)
    selected_citation_metrics = tuple(
        m for m in selected_turn_metrics if m in CITATION_METRIC_NAMES
    )
    wants_citation_entailment = any(
        m in CITATION_ENTAILMENT_METRIC_NAMES for m in selected_citation_metrics
    )
    needs_ragas = any(m in ALL_MULTITURN_RAGAS_METRIC_NAMES for m in selected_metrics)
    wants_passage_recall = "passage_recall" in selected_turn_metrics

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
        resumed_records, loaded_usage = load_multiturn_checkpoint(config.resume_from)
        validate_multiturn_checkpoint(resumed_records, conversations)
        usage = Usage.from_dict(loaded_usage)
        _seed_checkpoint_if_needed(
            config.resume_from, checkpoint_path, conversations, resumed_records, usage
        )
        logger.info(
            "Resuming %s: %d conversation(s) loaded from %s",
            resolved_name,
            len(resumed_records),
            config.resume_from,
        )

    if config.mode == "live":
        collection, points, manifest = _index_info(settings, require_nonempty=True)
    else:
        collection, points, manifest = "", None, None

    fixture_results: dict[str, ConversationResult] = {}
    if config.mode == "fixture":
        fixtures = load_multiturn_fixtures(config.fixture_path) if config.fixture_path else {}
        fixture_results = {
            res.conversation.id: res for res in apply_multiturn_fixtures(conversations, fixtures)
        }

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

    needs_live = config.mode == "live" and any(
        conv.id not in resumed_records for conv in conversations
    )
    live_pipeline = (
        MultiTurnLivePipeline(
            usage=usage,
            on_credits_exhausted=client.mark_credits_exhausted if client is not None else None,
        )
        if needs_live
        else None
    )
    if live_pipeline is not None:
        live_pipeline.initialize()
        reapply_eval_logging()

    pipeline_model = settings.LLM_MODEL if config.mode == "live" else "none"
    total_turns = sum(len(conv.turns) for conv in conversations)
    resumed_scored = sum(
        1
        for conv in conversations
        if _is_cached_conv_complete(
            resumed_records.get(conv.id),
            selected_citation_metrics=selected_citation_metrics,
            wants_citation_entailment=wants_citation_entailment,
        )
    )
    render_run_header(
        title="Multi-Turn Evaluation",
        run_name=resolved_name,
        dataset_label=(
            f"{config.dataset_path.name} ({len(conversations)} conversations, {total_turns} turns)"
        ),
        mode=config.mode,
        strategy=settings.RETRIEVAL_STRATEGY,
        top_k=settings.RETRIEVAL_TOP_K,
        metrics=selected_metrics,
        judge_model=judge_model,
        pipeline_model=pipeline_model,
        concurrency=config.concurrency,
        output_dir=resolved_output_dir,
        resumed_count=resumed_scored,
        total_count=len(conversations),
    )

    completed_by_id: dict[str, ConversationResult] = {}
    pending: list[ConversationSample] = []
    with RunTracker(len(conversations), "evaluate-multiturn", usage=usage) as tracker:
        for conv in conversations:
            cached = resumed_records.get(conv.id)
            if _is_cached_conv_complete(
                cached,
                selected_citation_metrics=selected_citation_metrics,
                wants_citation_entailment=wants_citation_entailment,
            ):
                assert cached is not None
                resumed_result = conversation_result_from_checkpoint(conv, cached)
                completed_by_id[conv.id] = resumed_result
                tracker.record_conversation(resumed_result, resumed=True)
            else:
                pending.append(conv)

        worker_count = min(config.concurrency, len(pending))
        if worker_count:
            logger.debug(
                "Evaluating %d conversation(s) with concurrency=%d metrics=%s",
                len(pending),
                worker_count,
                ",".join(selected_metrics),
            )
        pending_iter = iter(pending)

        async def _worker() -> None:
            for conversation in pending_iter:
                if _should_stop(client, stop_event):
                    return

                conv_started = time.perf_counter()
                cached = resumed_records.get(conversation.id)
                if cached is not None:
                    result = conversation_result_from_checkpoint(conversation, cached)
                elif live_pipeline is not None:
                    result = await live_pipeline.run_one(conversation)
                    if _has_credit_failure(client, result):
                        return
                    if not any("pipeline" in turn.failures for turn in result.turns):
                        append_multiturn_checkpoint(
                            checkpoint_path, result, scored=False, usage=usage.as_dict()
                        )
                    if stop_event is not None and stop_event.is_set():
                        return
                else:
                    result = fixture_results[conversation.id]

                for idx, turn_result in enumerate(result.turns):
                    if _should_stop(client, stop_event):
                        return
                    turn_result.judge_user_input = build_turn_judge_input(
                        result.turns[:idx], turn_result.turn
                    )
                    await _score_turn(
                        conversation_id=conversation.id,
                        turn_result=turn_result,
                        selected_turn_metrics=selected_turn_metrics,
                        ocr_sources=ocr_sources,
                        judge=judge,
                        embeddings=embeddings,
                        citation_verifier=citation_verifier,
                        client=client,
                    )
                    if _aborted(client):
                        return

                if selected_conv_metrics:
                    if _should_stop(client, stop_event):
                        return
                    await _score_conversation(
                        result=result,
                        selected_conv_metrics=selected_conv_metrics,
                        judge=judge,
                        embeddings=embeddings,
                        client=client,
                    )
                    if _aborted(client):
                        return

                append_multiturn_checkpoint(
                    checkpoint_path, result, scored=True, usage=usage.as_dict()
                )
                completed_by_id[conversation.id] = result
                tracker.record_conversation(result, elapsed=time.perf_counter() - conv_started)

                if stop_event is not None and stop_event.is_set():
                    return

        if worker_count:
            await asyncio.gather(*(_worker() for _ in range(worker_count)))

    completed = [completed_by_id[conv.id] for conv in conversations if conv.id in completed_by_id]
    if client is not None and client.credits_exhausted is not None:
        status, stop_reason = "insufficient_credits", client.credits_exhausted
    elif stop_event is not None and stop_event.is_set() and len(completed) < len(conversations):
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
        pipeline_model=settings.LLM_MODEL if config.mode == "live" else "none",
        started_at=started_at,
        duration_seconds=time.perf_counter() - started,
        collection=collection,
        index_points=points,
        index_manifest=manifest,
        status=status,
        total_samples=len(conversations),
        stop_reason=stop_reason,
    )
    report = build_multiturn_report(
        resolved_config,
        completed,
        usage.as_dict(),
        context,
        selected_turn_columns=[TURN_METRIC_COLUMNS[m] for m in selected_turn_metrics],
        selected_conversation_columns=[
            CONVERSATION_METRIC_COLUMNS[m] for m in selected_conv_metrics
        ],
    )
    write_multiturn_report(report, resolved_config, checkpoint_path=keep_checkpoint)
    return report


def build_conversation_metrics(
    names: Collection[str],
    conversation: ConversationSample,
) -> tuple[list[Any], dict[str, str], str | None]:
    """Instantiate legacy ragas.metrics multi-turn objects compatible with ragas.aevaluate()."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas.metrics import (  # type: ignore[import-untyped]
            AgentGoalAccuracyWithoutReference,
            AgentGoalAccuracyWithReference,
            TopicAdherenceScore,
        )

    metrics: list[Any] = []
    skipped: dict[str, str] = {}
    goal_mode: str | None = None

    for name in _CONVERSATION_SELECTOR_NAMES:
        if name not in names:
            continue
        if name == "agent_goal_accuracy":
            if conversation.reference:
                metrics.append(AgentGoalAccuracyWithReference(max_retries=3))
                goal_mode = "with_reference"
            else:
                metrics.append(AgentGoalAccuracyWithoutReference(max_retries=3))
                goal_mode = "without_reference"
        elif name == "agent_goal_accuracy_with_ref":
            if conversation.reference:
                metrics.append(
                    AgentGoalAccuracyWithReference(
                        name="agent_goal_accuracy_with_ref", max_retries=3
                    )
                )
            else:
                skipped["agent_goal_accuracy_with_ref"] = "No conversation reference"
        elif name == "agent_goal_accuracy_without_ref":
            metrics.append(
                AgentGoalAccuracyWithoutReference(
                    name="agent_goal_accuracy_without_ref", max_retries=3
                )
            )
        elif name == "topic_adherence":
            if conversation.reference_topics:
                # TopicAdherenceScore in RAGAS 0.4.3 does not accept max_retries in __init__.
                metrics.append(TopicAdherenceScore(mode="f1"))
            else:
                skipped["topic_adherence(mode=f1)"] = "No reference_topics"

    return metrics, skipped, goal_mode


async def _score_turn(
    *,
    conversation_id: str,
    turn_result: TurnResult,
    selected_turn_metrics: tuple[str, ...],
    ocr_sources: dict[str, str],
    judge: OpenRouterRagasLLM | None,
    embeddings: OpenRouterEmbeddings | None,
    citation_verifier: OpenRouterCitationVerifier | None,
    client: OpenRouterClient | None,
) -> None:
    if not selected_turn_metrics:
        return

    if "pipeline" in turn_result.failures:
        reason = (
            UPSTREAM_FAILURE_REASON
            if turn_result.failures["pipeline"] == UPSTREAM_FAILURE_REASON
            else "Skipped due to pipeline failure"
        )
        for name in selected_turn_metrics:
            col = TURN_METRIC_COLUMNS[name]
            turn_result.failures[col] = reason
        return

    ragas_names, run_passage, citation_names, skipped = _plan_turn_metrics(
        turn_result, selected_turn_metrics
    )
    for col, reason in skipped.items():
        if col not in turn_result.scores:
            turn_result.skipped[col] = reason

    if (
        run_passage
        and "passage_recall" not in turn_result.scores
        and "passage_recall" not in turn_result.skipped
    ):
        proxy = DatasetSample(
            id=f"{conversation_id}#t{turn_result.turn_index}",
            user_input=turn_result.judge_user_input or turn_result.turn.user_input,
            reference=turn_result.turn.reference or "",
            reference_contexts=turn_result.turn.reference_contexts,
            metadata=turn_result.turn.metadata,
        )
        pr_score, pr_failure = score_passage_recall(
            proxy,
            turn_result.retrieved_contexts,
            turn_result.retrieved_chunks,
            ocr_sources,
        )
        if pr_failure is not None:
            turn_result.failures["passage_recall"] = pr_failure
        elif pr_score is not None:
            turn_result.failures.pop("passage_recall", None)
            turn_result.scores["passage_recall"] = pr_score

    if citation_names:
        wants_entailment = any(name in CITATION_ENTAILMENT_METRIC_NAMES for name in citation_names)
        needs_citation = any(
            name not in turn_result.scores and name not in turn_result.skipped
            for name in citation_names
        ) or (wants_entailment and turn_result.citation_audit is None)
        if needs_citation:
            await _score_turn_citations(
                turn_result=turn_result,
                citation_names=citation_names,
                wants_entailment=wants_entailment,
                verifier=citation_verifier,
                client=client,
            )
            if _aborted(client):
                return

    pending_ragas = [
        name
        for name in ragas_names
        if TURN_METRIC_COLUMNS[name] not in turn_result.scores
        and TURN_METRIC_COLUMNS[name] not in turn_result.skipped
    ]
    if not pending_ragas:
        return

    cleaned_response = strip_citations(turn_result.response)
    if not cleaned_response:
        for name in pending_ragas:
            turn_result.failures[TURN_METRIC_COLUMNS[name]] = "Empty response"
        return

    assert judge is not None and embeddings is not None
    metrics = build_metrics(pending_ragas)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas import EvaluationDataset, SingleTurnSample, aevaluate

    judge_input = turn_result.judge_user_input or turn_result.turn.user_input
    dataset = EvaluationDataset(
        samples=[
            SingleTurnSample(
                user_input=judge_input,
                retrieved_contexts=turn_result.retrieved_contexts,
                response=cleaned_response,
                reference=turn_result.turn.reference or "",
                reference_contexts=list(turn_result.turn.reference_contexts),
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
    if _aborted(client):
        return

    frame = outcome.to_pandas()
    if len(frame) != 1:
        raise RuntimeError(f"RAGAS returned {len(frame)} score rows for 1 turn")
    if "user_input" in frame.columns and frame.iloc[0]["user_input"] != judge_input:
        raise RuntimeError("RAGAS turn score row user_input mismatch")
    _apply_row_scores(turn_result.scores, turn_result.failures, frame.iloc[0], frame.columns)


async def _score_conversation(
    *,
    result: ConversationResult,
    selected_conv_metrics: tuple[str, ...],
    judge: OpenRouterRagasLLM | None,
    embeddings: OpenRouterEmbeddings | None,
    client: OpenRouterClient | None,
) -> None:
    if any("pipeline" in turn.failures for turn in result.turns):
        for name in selected_conv_metrics:
            result.failures[CONVERSATION_METRIC_COLUMNS[name]] = "Skipped due to pipeline failure"
        return

    metrics, skipped, goal_mode = build_conversation_metrics(
        selected_conv_metrics, result.conversation
    )
    if goal_mode is not None:
        result.goal_accuracy_mode = goal_mode
    for col, reason in skipped.items():
        if col not in result.scores:
            result.skipped[col] = reason

    pending_metrics = [
        metric
        for metric in metrics
        if _metric_column_name(metric) not in result.scores
        and _metric_column_name(metric) not in result.skipped
    ]
    if not pending_metrics:
        return

    cleaned_responses = [strip_citations(turn.response) for turn in result.turns]
    if not any(cleaned_responses):
        for metric in pending_metrics:
            result.failures[_metric_column_name(metric)] = "Empty response"
        return

    assert judge is not None and embeddings is not None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas import EvaluationDataset, MultiTurnSample, aevaluate
        from ragas.messages import AIMessage as RagasAIMessage
        from ragas.messages import HumanMessage as RagasHumanMessage

    messages: list[Any] = []
    for turn_result, cleaned in zip(result.turns, cleaned_responses, strict=True):
        messages.append(RagasHumanMessage(content=turn_result.turn.user_input))
        messages.append(RagasAIMessage(content=cleaned))

    sample_kwargs: dict[str, Any] = {"user_input": messages}
    if result.conversation.reference is not None:
        sample_kwargs["reference"] = result.conversation.reference
    if result.conversation.reference_topics:
        sample_kwargs["reference_topics"] = list(result.conversation.reference_topics)

    dataset = EvaluationDataset(samples=[MultiTurnSample(**sample_kwargs)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        outcome = await aevaluate(
            dataset=dataset,
            metrics=pending_metrics,
            llm=judge,
            embeddings=embeddings,
            show_progress=False,
            raise_exceptions=False,
        )
    if _aborted(client):
        return

    frame = outcome.to_pandas()
    if len(frame) != 1:
        raise RuntimeError(f"RAGAS returned {len(frame)} score rows for 1 conversation")
    _apply_row_scores(result.scores, result.failures, frame.iloc[0], frame.columns)


def _plan_turn_metrics(
    turn_result: TurnResult,
    selected_turn_metrics: tuple[str, ...],
) -> tuple[list[str], bool, list[str], dict[str, str]]:
    turn = turn_result.turn
    skipped: dict[str, str] = {}

    if is_non_evaluative_turn(turn):
        for name in selected_turn_metrics:
            skipped[TURN_METRIC_COLUMNS[name]] = "Non-evaluative turn"
        return [], False, [], skipped

    answerable = turn.metadata.get("answerable")
    ragas_names: list[str] = []
    citation_names: list[str] = []
    run_passage = False

    for name in selected_turn_metrics:
        col = TURN_METRIC_COLUMNS[name]
        if name == "passage_recall":
            if answerable is False:
                skipped[col] = "Unanswerable turn"
            elif not turn.reference_contexts:
                skipped[col] = "No reference_contexts"
            else:
                run_passage = True
        elif name in CITATION_METRIC_NAMES:
            citation_names.append(name)
        elif name == "factual_correctness":
            if not turn.reference:
                skipped[col] = "No turn reference"
            else:
                ragas_names.append(name)
        elif name == "context_recall":
            if answerable is False:
                skipped[col] = "Unanswerable turn"
            elif not turn.reference:
                skipped[col] = "No turn reference"
            else:
                ragas_names.append(name)
        elif name == "faithfulness":
            if not turn_result.retrieved_contexts:
                skipped[col] = (
                    "No retrieved contexts on unanswerable turn"
                    if answerable is False
                    else "No retrieved contexts"
                )
            else:
                ragas_names.append(name)
        elif name in TURN_RAGAS_METRIC_NAMES:
            ragas_names.append(name)

    return ragas_names, run_passage, citation_names, skipped


async def _score_turn_citations(
    *,
    turn_result: TurnResult,
    citation_names: list[str],
    wants_entailment: bool,
    verifier: OpenRouterCitationVerifier | None,
    client: OpenRouterClient | None,
) -> None:
    raw_answerable = turn_result.turn.metadata.get("answerable")
    answerable = raw_answerable if isinstance(raw_answerable, bool) else None
    try:
        outcome = await evaluate_response_citations(
            turn_result.response,
            turn_result.retrieved_contexts,
            verifier,
            answerable=answerable,
            compute_entailment=wants_entailment,
        )
    except (InsufficientCreditsError, InterruptedError):
        return
    except Exception as exc:
        if _aborted(client):
            return
        if CITATION_VALIDITY_METRIC in citation_names:
            validity = score_citation_validity(
                turn_result.response, turn_result.retrieved_contexts, answerable=answerable
            )
            if validity.score is not None:
                turn_result.failures.pop(CITATION_VALIDITY_METRIC, None)
                turn_result.skipped.pop(CITATION_VALIDITY_METRIC, None)
                turn_result.scores[CITATION_VALIDITY_METRIC] = validity.score
            elif validity.skip_reason is not None:
                turn_result.failures.pop(CITATION_VALIDITY_METRIC, None)
                turn_result.skipped[CITATION_VALIDITY_METRIC] = validity.skip_reason
        for name in citation_names:
            if name == CITATION_VALIDITY_METRIC:
                continue
            turn_result.failures[name] = str(exc)
        return

    for name in citation_names:
        if name in outcome.scores:
            turn_result.failures.pop(name, None)
            turn_result.skipped.pop(name, None)
            turn_result.scores[name] = outcome.scores[name]
        elif name in outcome.skipped:
            turn_result.failures.pop(name, None)
            turn_result.skipped[name] = outcome.skipped[name]
        elif name in outcome.failures:
            turn_result.failures[name] = outcome.failures[name]
    turn_result.citation_audit = outcome.audit


def _is_cached_conv_complete(
    cached: dict[str, Any] | None,
    *,
    selected_citation_metrics: tuple[str, ...],
    wants_citation_entailment: bool,
) -> bool:
    if cached is None or not cached.get("scored"):
        return False
    if not selected_citation_metrics:
        return True
    for raw_turn in cached.get("turns") or []:
        if not isinstance(raw_turn, dict):
            continue
        scores = raw_turn.get("scores") or {}
        skipped = raw_turn.get("skipped") or {}
        if any(m not in scores and m not in skipped for m in selected_citation_metrics):
            return False
        if (
            wants_citation_entailment
            and any(m in scores for m in selected_citation_metrics)
            and not isinstance(raw_turn.get("citation_audit"), dict)
        ):
            return False
    return True


def _apply_row_scores(
    scores: dict[str, float],
    failures: dict[str, str],
    row: Any,
    columns: Any,
) -> None:
    for column in columns:
        if column in _NON_METRIC_COLUMNS:
            continue
        numeric = _as_score(row[column])
        if numeric is None:
            failures[str(column)] = "RAGAS returned no score"
        else:
            failures.pop(str(column), None)
            scores[str(column)] = round(numeric, 4)


def _resolve_run_name(config: MultiTurnEvaluationConfig, started_at: datetime) -> str:
    if config.run_name:
        return config.run_name
    if config.resume_from is not None:
        return checkpoint_run_name(config.resume_from)
    return f"{started_at:%Y%m%d_%H%M%S}_{config.dataset_path.stem}"


def _seed_checkpoint_if_needed(
    source: Path,
    target: Path,
    conversations: list[ConversationSample],
    records: dict[str, dict[str, Any]],
    usage: Usage,
) -> None:
    if source.resolve() == target.resolve():
        return
    usage_dict = usage.as_dict()
    for conv in conversations:
        record = records.get(conv.id)
        if record is None:
            continue
        append_multiturn_checkpoint(
            target,
            conversation_result_from_checkpoint(conv, record),
            scored=bool(record.get("scored")),
            usage=usage_dict,
        )


def _should_stop(client: OpenRouterClient | None, stop_event: threading.Event | None) -> bool:
    if client is not None and client.credits_exhausted is not None:
        return True
    return stop_event is not None and stop_event.is_set()


def _aborted(client: OpenRouterClient | None) -> bool:
    if client is None:
        return False
    if client.credits_exhausted is not None:
        logger.error(
            "Stopping multi-turn evaluation: credits exhausted (%s)", client.credits_exhausted
        )
        return True
    return client.interrupted


def _has_credit_failure(client: OpenRouterClient | None, result: ConversationResult) -> bool:
    if client is None:
        return False
    if client.credits_exhausted is not None:
        return True
    for turn in result.turns:
        err = turn.failures.get("pipeline", "")
        if err and is_insufficient_credits_text(err):
            client.mark_credits_exhausted(err)
            return True
    return False
