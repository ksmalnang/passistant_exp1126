"""Build and write multi-turn JSON, per-turn CSV, and Markdown evaluation reports."""

from __future__ import annotations

import csv
import io
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.eval.citation_eval import aggregate_citation_audits
from src.eval.models import RunContext, resolve_output_dir, resolve_output_formats
from src.eval.multiturn.models import (
    ConversationResult,
    MultiTurnEvaluationConfig,
    TurnResult,
)
from src.eval.reporting import render_citation_summary_markdown

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
EVALUATION_TYPE = "multi_turn"
CONVERSATION_BREAKDOWN_FIELDS = ("category", "topic", "dataset_version")
_NON_METRIC_FAILURES = {"pipeline"}


def build_multiturn_report(
    config: MultiTurnEvaluationConfig,
    results: list[ConversationResult],
    usage: dict[str, Any],
    context: RunContext,
    *,
    selected_turn_columns: Sequence[str] = (),
    selected_conversation_columns: Sequence[str] = (),
) -> dict[str, Any]:
    """Assemble the canonical multi-turn report payload."""
    total_turns = sum(len(conv.turns) for conv in results)
    run_info: dict[str, Any] = {
        "name": run_name(config, context),
        "status": context.status,
        "started_at": context.started_at.isoformat(),
        "duration_seconds": round(context.duration_seconds, 1),
        "mode": config.mode,
        "dataset": {
            "name": config.dataset_path.name,
            "path": str(config.dataset_path),
            "conversation_count": len(results),
            "total_conversations": (
                context.total_samples if context.total_samples is not None else len(results)
            ),
            "turn_count": total_turns,
        },
        "retrieval": {"strategy": context.strategy, "top_k": context.top_k},
        "index": {
            "collection": context.collection,
            "points": context.index_points,
            "manifest": context.index_manifest,
        },
        "models": {
            "judge": context.judge_model,
            "embedding": context.embedding_model,
            "pipeline": context.pipeline_model,
        },
    }
    if context.stop_reason:
        run_info["stop_reason"] = context.stop_reason

    aggregate = aggregate_multiturn_scores(
        results,
        selected_turn_columns=selected_turn_columns,
        selected_conversation_columns=selected_conversation_columns,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "evaluation_type": EVALUATION_TYPE,
        "run": run_info,
        "aggregate": aggregate,
        "breakdown": multiturn_breakdown(
            results,
            selected_turn_columns=selected_turn_columns,
            selected_conversation_columns=selected_conversation_columns,
        ),
        "usage": usage,
        "conversations": [_conversation_record(result) for result in results],
    }


def write_multiturn_report(
    report: dict[str, Any],
    config: MultiTurnEvaluationConfig,
    *,
    checkpoint_path: Path | None = None,
) -> dict[str, Path]:
    """Write the multi-turn report atomically in the requested formats (JSON always)."""
    name = report["run"]["name"]
    strategy = str(report["run"].get("retrieval", {}).get("strategy") or "").strip() or None
    output_dir = resolve_output_dir(
        config.output_dir,
        dataset_name=config.dataset_path.stem,
        strategy=strategy,
    )
    formats = resolve_output_formats(config.output_formats)
    paths: dict[str, Path] = {"json": output_dir / f"{name}.json"}
    if "csv" in formats:
        paths["csv"] = output_dir / f"{name}.csv"
    if "markdown" in formats:
        paths["markdown"] = output_dir / f"{name}.md"
    if checkpoint_path is not None:
        paths["checkpoint"] = checkpoint_path
    report["artifacts"] = {key: str(path) for key, path in paths.items()}
    output_dir.mkdir(parents=True, exist_ok=True)

    _atomic_write_text(paths["json"], json.dumps(report, indent=2, ensure_ascii=False))
    if "csv" in paths:
        _write_turns_csv(report, paths["csv"])
    if "markdown" in paths:
        _atomic_write_text(paths["markdown"], render_multiturn_markdown(report))
    logger.debug(
        "Wrote multi-turn report artifacts: %s", ", ".join(str(path) for path in paths.values())
    )
    return paths


def run_name(config: MultiTurnEvaluationConfig, context: RunContext) -> str:
    if config.run_name:
        return config.run_name
    return f"{context.started_at:%Y%m%d_%H%M%S}_{config.dataset_path.stem}"


def aggregate_multiturn_scores(
    results: list[ConversationResult],
    *,
    selected_turn_columns: Sequence[str] = (),
    selected_conversation_columns: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute conversation-level, macro turn-level, and micro turn-level aggregates."""
    all_turns = [turn for conv in results for turn in conv.turns]
    conv_cols = _collect_conversation_columns(results, selected_conversation_columns)
    turn_cols = _collect_turn_columns(all_turns, selected_turn_columns)

    conv_metrics = {col: _aggregate_conv_metric(results, col) for col in conv_cols}
    turn_macro = {col: _aggregate_turn_macro(results, col) for col in turn_cols}
    turn_micro = {col: _aggregate_turn_micro(all_turns, col) for col in turn_cols}

    # Primary unified view used by compare-multiturn: conversation metrics + macro turn metrics.
    primary = dict(sorted({**conv_metrics, **turn_macro}.items()))
    summary: dict[str, Any] = {
        "conversation_count": len(results),
        "turn_count": len(all_turns),
        "conversation_metrics": conv_metrics,
        "turn_metrics_macro": turn_macro,
        "turn_metrics_micro": turn_micro,
        "metrics": primary,
    }
    audits = [turn.citation_audit for turn in all_turns if turn.citation_audit is not None]
    if audits:
        summary["citation_summary"] = aggregate_citation_audits(audits)
    return summary


def multiturn_breakdown(
    results: list[ConversationResult],
    *,
    selected_turn_columns: Sequence[str] = (),
    selected_conversation_columns: Sequence[str] = (),
) -> dict[str, Any]:
    """Slice scores by conversation metadata and by turn attributes (position, type, answerable)."""
    conv_breakdown: dict[str, Any] = {}
    for field in CONVERSATION_BREAKDOWN_FIELDS:
        groups: dict[str, list[ConversationResult]] = {}
        for result in results:
            value = result.conversation.metadata.get(field)
            if value is not None:
                groups.setdefault(str(value), []).append(result)
        if groups:
            conv_breakdown[field] = {
                value: aggregate_multiturn_scores(
                    group,
                    selected_turn_columns=selected_turn_columns,
                    selected_conversation_columns=selected_conversation_columns,
                )
                for value, group in sorted(groups.items())
            }

    all_turns = [turn for conv in results for turn in conv.turns]
    turn_cols = _collect_turn_columns(all_turns, selected_turn_columns)
    turn_breakdown: dict[str, Any] = {}

    by_index: dict[int, list[TurnResult]] = {}
    by_type: dict[str, list[TurnResult]] = {}
    by_answerable: dict[str, list[TurnResult]] = {}
    for turn in all_turns:
        by_index.setdefault(turn.turn_index, []).append(turn)
        turn_type = turn.turn.metadata.get("turn_type")
        if turn_type is not None:
            by_type.setdefault(str(turn_type), []).append(turn)
        answerable = turn.turn.metadata.get("answerable")
        if answerable is not None:
            by_answerable.setdefault(str(answerable), []).append(turn)

    if by_index:
        turn_breakdown["turn_index"] = {
            str(idx): _turn_group_summary(group, turn_cols)
            for idx, group in sorted(by_index.items())
        }
    if by_type:
        turn_breakdown["turn_type"] = {
            value: _turn_group_summary(group, turn_cols) for value, group in sorted(by_type.items())
        }
    if by_answerable:
        turn_breakdown["answerable"] = {
            value: _turn_group_summary(group, turn_cols)
            for value, group in sorted(by_answerable.items())
        }

    return {"conversation": conv_breakdown, "turn": turn_breakdown}


def render_multiturn_markdown(report: dict[str, Any]) -> str:
    """Render a readable Markdown summary of a multi-turn evaluation report."""
    run = report["run"]
    agg = report["aggregate"]
    conv_count = run["dataset"]["conversation_count"]
    total_convs = run["dataset"].get("total_conversations", conv_count)
    turn_count = run["dataset"]["turn_count"]
    conv_label = f"{conv_count}/{total_convs}" if total_convs != conv_count else str(conv_count)

    lines = [
        f"# RAGAS multi-turn evaluation — {run['dataset']['name']}",
        "",
        f"- Run: `{run['name']}`",
        f"- Mode: {run['mode']} | Retrieval: {run['retrieval']['strategy']} "
        f"(top_k={run['retrieval']['top_k']})",
        f"- Judge: {run['models']['judge']} | Embeddings: {run['models']['embedding']}",
        f"- Conversations: {conv_label} | Turns: {turn_count} | Duration: {run['duration_seconds']}s",
    ]
    if run.get("status", "completed") != "completed":
        reason = f" ({run['stop_reason']})" if run.get("stop_reason") else ""
        lines.append(f"- Status: **{run['status']}**{reason}")

    if agg["conversation_metrics"]:
        lines += [
            "",
            "## Conversation-level metrics",
            "",
            _table(
                ["metric", "mean", "scored", "skipped", "failed"],
                [
                    [
                        metric,
                        _number(entry["mean"]),
                        str(entry["scored"]),
                        str(entry["skipped"]),
                        str(entry["failed"]),
                    ]
                    for metric, entry in agg["conversation_metrics"].items()
                ],
            ),
        ]

    if agg["turn_metrics_macro"]:
        lines += [
            "",
            "## Per-turn RAG metrics (Macro vs Micro)",
            "",
            _table(
                [
                    "metric",
                    "macro mean",
                    "macro (scored/skip/fail)",
                    "micro mean",
                    "micro (scored/skip/fail)",
                ],
                [
                    [
                        metric,
                        _number(macro["mean"]),
                        f"{macro['scored']}/{macro['skipped']}/{macro['failed']}",
                        _number(agg["turn_metrics_micro"][metric]["mean"]),
                        (
                            f"{agg['turn_metrics_micro'][metric]['scored']}/"
                            f"{agg['turn_metrics_micro'][metric]['skipped']}/"
                            f"{agg['turn_metrics_micro'][metric]['failed']}"
                        ),
                    ]
                    for metric, macro in agg["turn_metrics_macro"].items()
                ],
            ),
        ]

    citation_summary = agg.get("citation_summary")
    if isinstance(citation_summary, dict):
        lines.extend(render_citation_summary_markdown(citation_summary))

    primary_metrics = list(agg["metrics"])
    for field, groups in report["breakdown"]["conversation"].items():
        lines += [
            "",
            f"## Conversation breakdown by {field}",
            "",
            _table(
                ["value", "convs", "turns", *primary_metrics],
                [
                    [
                        value,
                        str(entry["conversation_count"]),
                        str(entry["turn_count"]),
                        *[_metric_mean_cell(entry["metrics"], m) for m in primary_metrics],
                    ]
                    for value, entry in groups.items()
                ],
            ),
        ]

    turn_metrics = list(agg["turn_metrics_micro"])
    for field, groups in report["breakdown"]["turn"].items():
        lines += [
            "",
            f"## Turn breakdown by {field}",
            "",
            _table(
                ["value", "turns", *turn_metrics],
                [
                    [
                        value,
                        str(entry["turn_count"]),
                        *[_metric_mean_cell(entry["metrics"], m) for m in turn_metrics],
                    ]
                    for value, entry in groups.items()
                ],
            ),
        ]

    conv_metrics = list(agg["conversation_metrics"])
    lines += [
        "",
        "## Per-conversation summary",
        "",
        _table(
            ["id", "category", "turns", *conv_metrics, *turn_metrics],
            [
                [
                    conv["id"],
                    str(conv["metadata"].get("category", "-")),
                    str(len(conv["turns"])),
                    *[_number(conv["scores"].get(m)) for m in conv_metrics],
                    *[_number(conv["turn_scores_macro"].get(m)) for m in turn_metrics],
                ]
                for conv in report["conversations"]
            ],
        ),
        "",
        "## Per-turn scores",
        "",
        _table(
            ["conversation_id", "turn", "type", "intent", "contexts", *turn_metrics],
            [
                [
                    conv["id"],
                    str(turn["turn_index"]),
                    str(turn["metadata"].get("turn_type", "-")),
                    str(turn.get("intent") or "-"),
                    str(turn["retrieved_context_count"]),
                    *[_number(turn["scores"].get(m)) for m in turn_metrics],
                ]
                for conv in report["conversations"]
                for turn in conv["turns"]
            ],
        ),
        "",
    ]
    return "\n".join(lines)


def _write_turns_csv(report: dict[str, Any], path: Path) -> None:
    turn_metrics = list(report["aggregate"]["turn_metrics_micro"])
    conv_metrics = list(report["aggregate"]["conversation_metrics"])
    fieldnames = [
        "conversation_id",
        "turn_index",
        "category",
        "topic",
        "turn_type",
        "answerable",
        "user_input",
        "intent",
        "resolved_query",
        "follow_up",
        "retrieved_context_count",
        "response_chars",
        *turn_metrics,
        *[f"conv_{metric}" for metric in conv_metrics],
        "skipped_metrics",
        "failed_metrics",
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for conv in report["conversations"]:
        conv_meta = conv["metadata"]
        for turn in conv["turns"]:
            turn_meta = turn["metadata"]
            skipped = [*turn.get("skipped", {}), *(f"conv:{k}" for k in conv.get("skipped", {}))]
            failed = [*turn.get("failures", {}), *(f"conv:{k}" for k in conv.get("failures", {}))]
            row: dict[str, Any] = {
                "conversation_id": conv["id"],
                "turn_index": turn["turn_index"],
                "category": conv_meta.get("category", ""),
                "topic": conv_meta.get("topic", ""),
                "turn_type": turn_meta.get("turn_type", ""),
                "answerable": turn_meta.get("answerable", ""),
                "user_input": turn["user_input"],
                "intent": turn.get("intent") or "",
                "resolved_query": turn.get("resolved_query") or "",
                "follow_up": "" if turn.get("follow_up") is None else turn["follow_up"],
                "retrieved_context_count": turn["retrieved_context_count"],
                "response_chars": len(turn["response"]),
                "skipped_metrics": ";".join(skipped),
                "failed_metrics": ";".join(failed),
            }
            for metric in turn_metrics:
                row[metric] = turn["scores"].get(metric, "")
            for metric in conv_metrics:
                row[f"conv_{metric}"] = conv["scores"].get(metric, "")
            writer.writerow(row)
    _atomic_write_text(path, buffer.getvalue())


def _conversation_record(result: ConversationResult) -> dict[str, Any]:
    turn_cols = _collect_turn_columns(result.turns, ())
    turn_scores_macro: dict[str, float] = {}
    for col in turn_cols:
        values = [turn.scores[col] for turn in result.turns if col in turn.scores]
        if values:
            turn_scores_macro[col] = round(sum(values) / len(values), 4)

    return {
        "id": result.conversation.id,
        "session_id": result.session_id,
        "reference": result.conversation.reference,
        "reference_topics": list(result.conversation.reference_topics),
        "goal_accuracy_mode": result.goal_accuracy_mode,
        "scores": dict(result.scores),
        "turn_scores_macro": turn_scores_macro,
        "skipped": dict(result.skipped),
        "failures": dict(result.failures),
        "metadata": dict(result.conversation.metadata),
        "turns": [_turn_record(turn) for turn in result.turns],
    }


def _turn_record(turn: TurnResult) -> dict[str, Any]:
    record: dict[str, Any] = {
        "turn_index": turn.turn_index,
        "user_input": turn.turn.user_input,
        "standalone_query": turn.turn.standalone_query,
        "judge_user_input": turn.judge_user_input,
        "reference": turn.turn.reference,
        "response": turn.response,
        "intent": turn.intent,
        "resolved_query": turn.resolved_query,
        "follow_up": turn.follow_up,
        "retrieved_context_count": len(turn.retrieved_contexts),
        "retrieved_contexts": list(turn.retrieved_contexts),
        "retrieved_chunks": list(turn.retrieved_chunks),
        "citations": list(turn.citations),
        "retrieval_warning": turn.retrieval_warning,
        "graph_trace": dict(turn.graph_trace),
        "scores": dict(turn.scores),
        "skipped": dict(turn.skipped),
        "failures": dict(turn.failures),
        "metadata": dict(turn.turn.metadata),
    }
    if turn.citation_audit is not None:
        record["citation_audit"] = turn.citation_audit
    return record


def _collect_conversation_columns(
    results: list[ConversationResult], selected: Sequence[str]
) -> list[str]:
    cols = set(selected)
    for conv in results:
        cols.update(conv.scores)
        cols.update(conv.skipped)
        cols.update(k for k in conv.failures if k not in _NON_METRIC_FAILURES)
    return sorted(cols)


def _collect_turn_columns(turns: list[TurnResult], selected: Sequence[str]) -> list[str]:
    cols = set(selected)
    for turn in turns:
        cols.update(turn.scores)
        cols.update(turn.skipped)
        cols.update(k for k in turn.failures if k not in _NON_METRIC_FAILURES)
    return sorted(cols)


def _aggregate_conv_metric(results: list[ConversationResult], col: str) -> dict[str, Any]:
    values = [conv.scores[col] for conv in results if col in conv.scores]
    skipped = sum(1 for conv in results if col not in conv.scores and col in conv.skipped)
    failed = sum(
        1
        for conv in results
        if col not in conv.scores and col not in conv.skipped and col in conv.failures
    )
    return _metric_entry(values, skipped=skipped, failed=failed)


def _aggregate_turn_micro(turns: list[TurnResult], col: str) -> dict[str, Any]:
    values = [turn.scores[col] for turn in turns if col in turn.scores]
    skipped = sum(1 for turn in turns if col not in turn.scores and col in turn.skipped)
    failed = sum(
        1
        for turn in turns
        if col not in turn.scores and col not in turn.skipped and col in turn.failures
    )
    return _metric_entry(values, skipped=skipped, failed=failed)


def _aggregate_turn_macro(results: list[ConversationResult], col: str) -> dict[str, Any]:
    conv_means: list[float] = []
    skipped = 0
    failed = 0
    for conv in results:
        turn_vals = [turn.scores[col] for turn in conv.turns if col in turn.scores]
        if turn_vals:
            conv_means.append(sum(turn_vals) / len(turn_vals))
        elif any(col in turn.failures for turn in conv.turns):
            failed += 1
        elif any(col in turn.skipped for turn in conv.turns):
            skipped += 1
    return _metric_entry(conv_means, skipped=skipped, failed=failed)


def _turn_group_summary(turns: list[TurnResult], turn_cols: list[str]) -> dict[str, Any]:
    return {
        "turn_count": len(turns),
        "metrics": {col: _aggregate_turn_micro(turns, col) for col in turn_cols},
    }


def _metric_entry(values: list[float], *, skipped: int, failed: int) -> dict[str, Any]:
    return {
        "mean": round(sum(values) / len(values), 4) if values else None,
        "scored": len(values),
        "skipped": skipped,
        "failed": failed,
    }


def _atomic_write_text(path: Path, content: str) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def _metric_mean_cell(metrics: dict[str, Any], metric: str) -> str:
    entry = metrics.get(metric) or {}
    return _number(entry.get("mean"))


def _number(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "-"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)
