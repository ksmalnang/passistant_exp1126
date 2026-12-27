"""Read, validate, and write multi-turn evaluation testsets in JSONL form."""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from src.eval.dataset import QUESTION_TYPES, DatasetError
from src.eval.multiturn.models import (
    NON_EVALUATIVE_TURN_TYPES,
    ConversationSample,
    TurnSample,
    is_non_evaluative_turn,
)

logger = logging.getLogger(__name__)

CONVERSATION_METADATA_STR_FIELDS = (
    "category",
    "topic",
    "author",
    "dataset_version",
    "source_doc_version",
)
CONVERSATION_STAT_FIELDS = ("category", "topic", "dataset_version")
TURN_STAT_FIELDS = ("turn_type", "answerable")


def load_multiturn_dataset(path: Path) -> list[ConversationSample]:
    """Load every conversation row of a multi-turn testset, raising once on errors."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    conversations: list[ConversationSample] = []
    errors: list[str] = []
    seen_ids: set[str] = set()

    for line_no, row, error in _iter_rows(path):
        if error is not None:
            errors.append(f"line {line_no}: {error}")
            continue
        try:
            conv = _parse_conversation(row, line_no)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if conv.id in seen_ids:
            errors.append(f"line {line_no}: duplicate conversation id {conv.id!r}")
            continue
        seen_ids.add(conv.id)
        conversations.append(conv)

    if errors:
        raise DatasetError(path, errors)
    if not conversations:
        raise DatasetError(path, ["dataset has no conversations"])
    logger.info("Loaded %d multi-turn conversations from %s", len(conversations), path)
    return conversations


def write_multiturn_dataset(path: Path, conversations: list[ConversationSample]) -> None:
    """Write conversations as one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for conversation in conversations:
            handle.write(json.dumps(_conversation_to_row(conversation), ensure_ascii=False) + "\n")
    logger.info("Wrote %d multi-turn conversations to %s", len(conversations), path)


def multiturn_dataset_stats(conversations: list[ConversationSample]) -> dict[str, Any]:
    """Summarise conversation shape, metadata distribution, and expected skip counts."""
    turn_counts = [len(conv.turns) for conv in conversations]
    all_turns = [turn for conv in conversations for turn in conv.turns]
    conv_counters: dict[str, Counter[str]] = {
        field: Counter() for field in CONVERSATION_STAT_FIELDS
    }
    turn_counters: dict[str, Counter[str]] = {field: Counter() for field in TURN_STAT_FIELDS}

    for conv in conversations:
        for field in CONVERSATION_STAT_FIELDS:
            value = conv.metadata.get(field)
            if value is not None:
                conv_counters[field][str(value)] += 1

    non_evaluative_turns = 0
    unanswerable_turns = 0
    for turn in all_turns:
        if is_non_evaluative_turn(turn):
            non_evaluative_turns += 1
        if turn.metadata.get("answerable") is False:
            unanswerable_turns += 1
        for field in TURN_STAT_FIELDS:
            value = turn.metadata.get(field)
            if value is not None:
                turn_counters[field][str(value)] += 1

    with_conv_reference = sum(1 for conv in conversations if conv.reference)
    with_reference_topics = sum(1 for conv in conversations if conv.reference_topics)

    return {
        "conversations": len(conversations),
        "total_turns": len(all_turns),
        "min_turns": min(turn_counts) if turn_counts else 0,
        "max_turns": max(turn_counts) if turn_counts else 0,
        "avg_turns": round(len(all_turns) / len(conversations), 2) if conversations else 0.0,
        "evaluative_turns": len(all_turns) - non_evaluative_turns,
        "non_evaluative_turns": non_evaluative_turns,
        "unanswerable_turns": unanswerable_turns,
        "turns_with_reference": sum(1 for turn in all_turns if turn.reference),
        "turns_with_reference_contexts": sum(1 for turn in all_turns if turn.reference_contexts),
        "turns_with_standalone_query": sum(1 for turn in all_turns if turn.standalone_query),
        "conversations_with_reference": with_conv_reference,
        "conversations_with_reference_topics": with_reference_topics,
        "expected_skips": {
            "non_evaluative_turns": non_evaluative_turns,
            "context_recall_and_passage_recall_unanswerable_turns": unanswerable_turns,
            "conversations_without_reference": len(conversations) - with_conv_reference,
            "conversations_without_reference_topics": len(conversations) - with_reference_topics,
        },
        **{field: dict(conv_counters[field].most_common()) for field in CONVERSATION_STAT_FIELDS},
        **{field: dict(turn_counters[field].most_common()) for field in TURN_STAT_FIELDS},
    }


def _iter_rows(path: Path) -> Iterator[tuple[int, Any, str | None]]:
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            yield line_no, json.loads(line), None
        except json.JSONDecodeError as exc:
            yield line_no, None, f"invalid JSON ({exc.msg})"


def _parse_conversation(row: Any, line_no: int) -> ConversationSample:
    prefix = f"line {line_no}"
    if not isinstance(row, dict):
        raise ValueError(f"{prefix}: row must be a JSON object")
    if "id" not in row:
        raise ValueError(f"{prefix}: missing required field 'id'")
    if "turns" not in row:
        raise ValueError(f"{prefix}: missing required field 'turns'")

    conv_id = _required_text(row["id"], f"{prefix}: id")
    raw_turns = row["turns"]
    if not isinstance(raw_turns, list) or not raw_turns:
        raise ValueError(f"{prefix}: turns must be a non-empty list")

    turns = tuple(
        _parse_turn(item, f"{prefix}: turns[{idx}]") for idx, item in enumerate(raw_turns)
    )
    return ConversationSample(
        id=conv_id,
        turns=turns,
        reference=_optional_text(row.get("reference"), f"{prefix}: reference"),
        reference_topics=_parse_string_list(
            row.get("reference_topics"), f"{prefix}: reference_topics"
        ),
        metadata=_parse_conversation_metadata(row.get("metadata"), prefix),
    )


def _parse_turn(raw: Any, prefix: str) -> TurnSample:
    if not isinstance(raw, dict):
        raise ValueError(f"{prefix}: turn must be a JSON object")
    if "user_input" not in raw:
        raise ValueError(f"{prefix}: missing required field 'user_input'")

    user_input = _required_text(raw["user_input"], f"{prefix}: user_input")
    standalone_query = _optional_text(raw.get("standalone_query"), f"{prefix}: standalone_query")
    reference = _optional_text(raw.get("reference"), f"{prefix}: reference")
    reference_contexts = _parse_string_list(
        raw.get("reference_contexts"), f"{prefix}: reference_contexts"
    )
    metadata = _parse_turn_metadata(raw.get("metadata"), prefix)

    answerable = metadata.get("answerable")
    if answerable is False and reference is None:
        raise ValueError(
            f"{prefix}: answerable=false turn requires a non-empty reference "
            "(write the expected abstention/fallback answer)"
        )

    explicit_non_evaluative = (
        metadata.get("evaluate_rag") is False
        or metadata.get("turn_type") in NON_EVALUATIVE_TURN_TYPES
    )
    if reference is None and not explicit_non_evaluative:
        allowed = ", ".join(sorted(NON_EVALUATIVE_TURN_TYPES))
        raise ValueError(
            f"{prefix}: missing reference is only allowed on non-evaluative turns "
            f"(set metadata.turn_type to one of {allowed}, or metadata.evaluate_rag=false)"
        )

    return TurnSample(
        user_input=user_input,
        standalone_query=standalone_query,
        reference=reference,
        reference_contexts=reference_contexts,
        metadata=metadata,
    )


def _parse_conversation_metadata(value: Any, prefix: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{prefix}: metadata must be an object")
    for field in CONVERSATION_METADATA_STR_FIELDS:
        raw = value.get(field)
        if raw is not None and not isinstance(raw, str):
            raise ValueError(f"{prefix}: metadata.{field} must be a string")
    return dict(value)


def _parse_turn_metadata(value: Any, prefix: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{prefix}: metadata must be an object")

    question_type = value.get("question_type")
    if question_type is not None and question_type not in QUESTION_TYPES:
        raise ValueError(
            f"{prefix}: metadata.question_type must be one of {', '.join(sorted(QUESTION_TYPES))}"
        )

    answerable = value.get("answerable")
    if answerable is not None and not isinstance(answerable, bool):
        raise ValueError(f"{prefix}: metadata.answerable must be a boolean")

    evaluate_rag = value.get("evaluate_rag")
    if evaluate_rag is not None and not isinstance(evaluate_rag, bool):
        raise ValueError(f"{prefix}: metadata.evaluate_rag must be a boolean")

    turn_type = value.get("turn_type")
    if turn_type is not None and (not isinstance(turn_type, str) or not turn_type.strip()):
        raise ValueError(f"{prefix}: metadata.turn_type must be a non-empty string")

    source_doc_ids = value.get("source_doc_ids")
    if source_doc_ids is not None and (
        not isinstance(source_doc_ids, list)
        or not all(isinstance(item, str) for item in source_doc_ids)
    ):
        raise ValueError(f"{prefix}: metadata.source_doc_ids must be a list of strings")

    return dict(value)


def _parse_string_list(value: Any, label: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    items: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{label}[{index}] must be a non-empty string")
        items.append(item.strip())
    return tuple(items)


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _optional_text(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string when provided")
    return value.strip()


def _conversation_to_row(conversation: ConversationSample) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": conversation.id,
        "turns": [_turn_to_row(turn) for turn in conversation.turns],
    }
    if conversation.reference is not None:
        row["reference"] = conversation.reference
    if conversation.reference_topics:
        row["reference_topics"] = list(conversation.reference_topics)
    if conversation.metadata:
        row["metadata"] = conversation.metadata
    return row


def _turn_to_row(turn: TurnSample) -> dict[str, Any]:
    row: dict[str, Any] = {"user_input": turn.user_input}
    if turn.standalone_query is not None:
        row["standalone_query"] = turn.standalone_query
    if turn.reference is not None:
        row["reference"] = turn.reference
    if turn.reference_contexts:
        row["reference_contexts"] = list(turn.reference_contexts)
    if turn.metadata:
        row["metadata"] = turn.metadata
    return row
