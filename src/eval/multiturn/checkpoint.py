"""Append-only JSONL checkpointing for resumable multi-turn evaluations."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from src.eval.multiturn.models import ConversationResult, ConversationSample, TurnResult

logger = logging.getLogger(__name__)


def append_multiturn_checkpoint(
    path: Path,
    result: ConversationResult,
    *,
    scored: bool,
    usage: dict[str, Any] | None = None,
) -> None:
    """Append one conversation snapshot to the checkpoint and flush immediately."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "id": result.conversation.id,
        "user_inputs": [turn.user_input for turn in result.conversation.turns],
        "session_id": result.session_id,
        "goal_accuracy_mode": result.goal_accuracy_mode,
        "scores": dict(result.scores),
        "skipped": dict(result.skipped),
        "failures": dict(result.failures),
        "turns": [
            {
                "turn_index": turn_res.turn_index,
                "user_input": turn_res.turn.user_input,
                "response": turn_res.response,
                "retrieved_contexts": list(turn_res.retrieved_contexts),
                "retrieved_chunks": list(turn_res.retrieved_chunks),
                "intent": turn_res.intent,
                "resolved_query": turn_res.resolved_query,
                "follow_up": turn_res.follow_up,
                "citations": list(turn_res.citations),
                "retrieval_warning": turn_res.retrieval_warning,
                "graph_trace": dict(turn_res.graph_trace),
                "judge_user_input": turn_res.judge_user_input,
                "scores": dict(turn_res.scores),
                "skipped": dict(turn_res.skipped),
                "failures": dict(turn_res.failures),
                **(
                    {"citation_audit": turn_res.citation_audit}
                    if turn_res.citation_audit is not None
                    else {}
                ),
            }
            for turn_res in result.turns
        ],
        "scored": scored,
    }
    if usage is not None:
        record["run_usage"] = usage
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def load_multiturn_checkpoint(
    path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Load conversation checkpoint records keyed by id plus latest cumulative usage."""
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    if path.suffix == ".json":
        return _load_report_as_checkpoint(path)

    raw_lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records: dict[str, dict[str, Any]] = {}
    last_usage: dict[str, Any] | None = None

    for index, line in enumerate(raw_lines):
        is_last = index == len(raw_lines) - 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            if is_last:
                logger.warning("Ignoring truncated trailing checkpoint line in %s: %s", path, exc)
                break
            raise ValueError(f"Corrupted checkpoint line {index + 1} in {path}: {exc.msg}") from exc
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError(f"Invalid checkpoint entry at line {index + 1} in {path}")
        records[row["id"]] = row
        if isinstance(row.get("run_usage"), dict):
            last_usage = row["run_usage"]

    return records, last_usage


def _load_report_as_checkpoint(
    path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("evaluation_type") != "multi_turn"
        or not isinstance(payload.get("conversations"), list)
    ):
        raise ValueError(f"{path} is not a valid multi-turn evaluation report")

    records: dict[str, dict[str, Any]] = {}
    for conv in payload["conversations"]:
        if not isinstance(conv, dict) or not isinstance(conv.get("id"), str):
            continue
        raw_turns = conv.get("turns") or []
        if not isinstance(raw_turns, list):
            continue

        # Any pipeline failure invalidates the conversation session trace so live mode retries it.
        if any(
            isinstance(turn, dict) and "pipeline" in (turn.get("failures") or {})
            for turn in raw_turns
        ):
            continue

        conv_failures = dict(conv.get("failures") or {})
        has_any_response = any(
            isinstance(turn, dict) and bool(str(turn.get("response") or "").strip())
            for turn in raw_turns
        )
        has_retryable_conv_failure = has_any_response and any(
            _is_retryable_failure(reason) for reason in conv_failures.values()
        )
        has_retryable_turn_failure = any(
            isinstance(turn, dict)
            and bool(str(turn.get("response") or "").strip())
            and any(
                _is_retryable_failure(reason) for reason in (turn.get("failures") or {}).values()
            )
            for turn in raw_turns
        )
        records[conv["id"]] = {
            "id": conv["id"],
            "user_inputs": [
                str(turn.get("user_input") or "") for turn in raw_turns if isinstance(turn, dict)
            ],
            "session_id": conv.get("session_id"),
            "goal_accuracy_mode": conv.get("goal_accuracy_mode"),
            "scores": dict(conv.get("scores") or {}),
            "skipped": dict(conv.get("skipped") or {}),
            "failures": conv_failures,
            "turns": [
                {
                    "turn_index": int(turn.get("turn_index") or idx),
                    "user_input": str(turn.get("user_input") or ""),
                    "response": str(turn.get("response") or ""),
                    "retrieved_contexts": list(turn.get("retrieved_contexts") or []),
                    "retrieved_chunks": list(turn.get("retrieved_chunks") or []),
                    "intent": turn.get("intent"),
                    "resolved_query": turn.get("resolved_query"),
                    "follow_up": turn.get("follow_up"),
                    "citations": list(turn.get("citations") or []),
                    "retrieval_warning": turn.get("retrieval_warning"),
                    "graph_trace": dict(turn.get("graph_trace") or {}),
                    "judge_user_input": turn.get("judge_user_input"),
                    "scores": dict(turn.get("scores") or {}),
                    "skipped": dict(turn.get("skipped") or {}),
                    "failures": dict(turn.get("failures") or {}),
                    **(
                        {"citation_audit": turn["citation_audit"]}
                        if isinstance(turn.get("citation_audit"), dict)
                        else {}
                    ),
                }
                for idx, turn in enumerate(raw_turns, start=1)
                if isinstance(turn, dict)
            ],
            "scored": not (has_retryable_conv_failure or has_retryable_turn_failure),
        }

    usage = payload.get("usage")
    return records, usage if isinstance(usage, dict) else None


def _is_retryable_failure(reason: Any) -> bool:
    text = str(reason or "")
    return text != "Empty response" and not text.startswith("Skipped due to")


def validate_multiturn_checkpoint(
    records: dict[str, dict[str, Any]],
    conversations: list[ConversationSample],
) -> None:
    """Refuse to resume if checkpoint entries disagree with the current dataset."""
    by_id = {conv.id: conv for conv in conversations}
    for conv_id, record in records.items():
        conv = by_id.get(conv_id)
        if conv is None:
            raise ValueError(
                f"Checkpoint conversation {conv_id!r} does not match any conversation in dataset"
            )
        expected_inputs = [turn.user_input for turn in conv.turns]
        recorded_inputs = record.get("user_inputs")
        if recorded_inputs != expected_inputs:
            raise ValueError(f"Checkpoint conversation {conv_id!r} turns do not match the dataset")


def conversation_result_from_checkpoint(
    conversation: ConversationSample,
    record: dict[str, Any],
) -> ConversationResult:
    """Reconstruct a ConversationResult from a checkpoint row."""
    raw_turns = record.get("turns") or []
    turns: list[TurnResult] = []
    for idx, (turn_sample, raw) in enumerate(
        zip(conversation.turns, raw_turns, strict=True), start=1
    ):
        turns.append(
            TurnResult(
                turn_index=int(raw.get("turn_index") or idx),
                turn=turn_sample,
                response=str(raw.get("response") or ""),
                retrieved_contexts=[str(text) for text in (raw.get("retrieved_contexts") or [])],
                retrieved_chunks=list(raw.get("retrieved_chunks") or []),
                intent=raw.get("intent"),
                resolved_query=raw.get("resolved_query"),
                follow_up=raw.get("follow_up"),
                citations=list(raw.get("citations") or []),
                retrieval_warning=raw.get("retrieval_warning"),
                graph_trace=dict(raw.get("graph_trace") or {}),
                judge_user_input=raw.get("judge_user_input"),
                scores={str(k): float(v) for k, v in (raw.get("scores") or {}).items()},
                skipped={str(k): str(v) for k, v in (raw.get("skipped") or {}).items()},
                failures={str(k): str(v) for k, v in (raw.get("failures") or {}).items()},
                citation_audit=(
                    dict(raw["citation_audit"])
                    if isinstance(raw.get("citation_audit"), dict)
                    else None
                ),
            )
        )
    return ConversationResult(
        conversation=conversation,
        turns=turns,
        session_id=record.get("session_id"),
        goal_accuracy_mode=record.get("goal_accuracy_mode"),
        scores={str(k): float(v) for k, v in (record.get("scores") or {}).items()},
        skipped={str(k): str(v) for k, v in (record.get("skipped") or {}).items()},
        failures={str(k): str(v) for k, v in (record.get("failures") or {}).items()},
    )
