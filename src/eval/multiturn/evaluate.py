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
    OpenRouterClient,
    OpenRouterEmbeddings,
    OpenRouterRagasLLM,
    Usage,
    is_insufficient_credits_text,
    ragas_extra_body,
)
from src.eval.pipeline import strip_citations
from src.eval.progress import Progress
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
    if needs_ragas or config.mode == "live":
        client = OpenRouterClient(
            config.openrouter or default_openrouter_settings(),
            usage,
            stop_event=stop_event,
        )
    judge_model = (
        (settings.RAGAS_LLM_MODEL or settings.LLM_MODEL) if needs_ragas else "none (deterministic)"
    )
    embedding_model = (
        (settings.RAGAS_EMBEDDING_MODEL or settings.EMBEDDING_MODEL)
        if (needs_ragas or config.mode == "live")
        else "none"
    )
    if needs_ragas and client is not None:
        judge = OpenRouterRagasLLM(client, judge_model, extra_body=ragas_extra_body("llm"))
        embeddings = OpenRouterEmbeddings(
            client, embedding_model, extra_body=ragas_extra_body("embedding")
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

    completed_by_id: dict[str, ConversationResult] = {}
    pending: list[ConversationSample] = []
    progress = Progress(len(conversations), "evaluate-multiturn")
    for conv in conversations:
        cached = resumed_records.get(conv.id)
        if cached is not None and cached.get("scored"):
            completed_by_id[conv.id] = conversation_result_from_checkpoint(conv, cached)
            progress.advance(f"{conv.id} (resumed)")
        else:
            pending.append(conv)

    worker_count = min(config.concurrency, len(pending))
    if worker_count:
        logger.info(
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

            append_multiturn_checkpoint(checkpoint_path, result, scored=True, usage=usage.as_dict())
            completed_by_id[conversation.id] = result
            progress.advance(conversation.id)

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
    _log_summary(report)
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

    ragas_names, run_passage, skipped = _plan_turn_metrics(turn_result, selected_turn_metrics)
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
) -> tuple[list[str], bool, dict[str, str]]:
    turn = turn_result.turn
    skipped: dict[str, str] = {}

    if is_non_evaluative_turn(turn):
        for name in selected_turn_metrics:
            skipped[TURN_METRIC_COLUMNS[name]] = "Non-evaluative turn"
        return [], False, skipped

    answerable = turn.metadata.get("answerable")
    ragas_names: list[str] = []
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

    return ragas_names, run_passage, skipped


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


def _log_summary(report: dict[str, Any]) -> None:
    metrics = report["aggregate"]["metrics"]
    summary = " | ".join(
        f"{metric}={entry['mean']:.3f} (scored={entry['scored']}, skipped={entry['skipped']}, failed={entry['failed']})"
        if entry["mean"] is not None
        else f"{metric}=n/a (scored={entry['scored']}, skipped={entry['skipped']}, failed={entry['failed']})"
        for metric, entry in metrics.items()
    )
    logger.info("Multi-turn aggregate scores: %s", summary or "none")
    logger.info("Usage: %s", report["usage"])
