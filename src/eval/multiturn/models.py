"""Data models and metric definitions for multi-turn evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.eval.models import (
    CITATION_ENTAILMENT_METRIC_NAMES,
    CITATION_METRIC_NAMES,
    DEFAULT_CONCURRENCY,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_OUTPUT_FORMATS,
    Mode,
    OpenRouterSettings,
)

NON_EVALUATIVE_TURN_TYPES: frozenset[str] = frozenset({"greeting", "clarification", "chitchat"})

TURN_RAGAS_METRIC_NAMES = ("faithfulness", "context_recall", "factual_correctness")
CONVERSATION_RAGAS_METRIC_NAMES = ("agent_goal_accuracy", "topic_adherence")
EXPLICIT_GOAL_ACCURACY_METRIC_NAMES = (
    "agent_goal_accuracy_with_ref",
    "agent_goal_accuracy_without_ref",
)

ALL_MULTITURN_RAGAS_METRIC_NAMES = (
    *TURN_RAGAS_METRIC_NAMES,
    *CONVERSATION_RAGAS_METRIC_NAMES,
    *EXPLICIT_GOAL_ACCURACY_METRIC_NAMES,
)
DEFAULT_MULTITURN_RAGAS_METRIC_NAMES = (
    *TURN_RAGAS_METRIC_NAMES,
    *CONVERSATION_RAGAS_METRIC_NAMES,
)
DEFAULT_MULTITURN_ALL_METRIC_NAMES = (
    *TURN_RAGAS_METRIC_NAMES,
    "passage_recall",
    *CONVERSATION_RAGAS_METRIC_NAMES,
)
ALL_MULTITURN_METRIC_NAMES = (
    *TURN_RAGAS_METRIC_NAMES,
    "passage_recall",
    *CITATION_METRIC_NAMES,
    *CONVERSATION_RAGAS_METRIC_NAMES,
    *EXPLICIT_GOAL_ACCURACY_METRIC_NAMES,
)
MULTITURN_METRIC_ALIASES = (
    "ragas_turn",
    "ragas_conversation",
    "ragas",
    "all",
    "citation",
    "citation_entailment",
)
MULTITURN_METRIC_CHOICES = (*ALL_MULTITURN_METRIC_NAMES, *MULTITURN_METRIC_ALIASES)

TURN_METRIC_COLUMNS: dict[str, str] = {
    "faithfulness": "faithfulness",
    "context_recall": "context_recall",
    "factual_correctness": "factual_correctness(mode=f1)",
    "passage_recall": "passage_recall",
    **{name: name for name in CITATION_METRIC_NAMES},
}
CONVERSATION_METRIC_COLUMNS: dict[str, str] = {
    "agent_goal_accuracy": "agent_goal_accuracy",
    "agent_goal_accuracy_with_ref": "agent_goal_accuracy_with_ref",
    "agent_goal_accuracy_without_ref": "agent_goal_accuracy_without_ref",
    "topic_adherence": "topic_adherence(mode=f1)",
}


def resolve_multiturn_metrics(
    selected: Sequence[str] | None,
    *,
    include_passage_recall: bool,
) -> tuple[str, ...]:
    """Expand multi-turn metric selectors into canonical metric names."""
    if not selected:
        return (
            DEFAULT_MULTITURN_ALL_METRIC_NAMES
            if include_passage_recall
            else DEFAULT_MULTITURN_RAGAS_METRIC_NAMES
        )

    resolved: list[str] = []
    for raw in selected:
        if raw == "all":
            candidates = DEFAULT_MULTITURN_ALL_METRIC_NAMES
        elif raw == "ragas":
            candidates = DEFAULT_MULTITURN_RAGAS_METRIC_NAMES
        elif raw == "ragas_turn":
            candidates = TURN_RAGAS_METRIC_NAMES
        elif raw == "ragas_conversation":
            candidates = CONVERSATION_RAGAS_METRIC_NAMES
        elif raw == "citation":
            candidates = CITATION_METRIC_NAMES
        elif raw == "citation_entailment":
            candidates = CITATION_ENTAILMENT_METRIC_NAMES
        elif raw in ALL_MULTITURN_METRIC_NAMES:
            candidates = (raw,)
        else:
            raise ValueError(
                f"Unknown multi-turn metric {raw!r}; choose from {', '.join(MULTITURN_METRIC_CHOICES)}"
            )
        for name in candidates:
            if name not in resolved:
                resolved.append(name)
    return tuple(resolved)


@dataclass(frozen=True)
class TurnSample:
    """One user turn within a scripted multi-turn conversation."""

    user_input: str
    standalone_query: str | None = None
    reference: str | None = None
    reference_contexts: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConversationSample:
    """One multi-turn evaluation conversation in JSONL schema."""

    id: str
    turns: tuple[TurnSample, ...]
    reference: str | None = None
    reference_topics: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnResult:
    """Captured pipeline output and per-turn metric results for one turn."""

    turn_index: int
    turn: TurnSample
    response: str
    retrieved_contexts: list[str]
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    intent: str | None = None
    resolved_query: str | None = None
    follow_up: bool | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)
    retrieval_warning: str | None = None
    graph_trace: dict[str, Any] = field(default_factory=dict)
    judge_user_input: str | None = None
    scores: dict[str, float] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    citation_audit: dict[str, Any] | None = None


@dataclass
class ConversationResult:
    """Full turn trace and conversation-level RAGAS scores for one conversation."""

    conversation: ConversationSample
    turns: list[TurnResult]
    session_id: str | None = None
    goal_accuracy_mode: str | None = None
    scores: dict[str, float] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    citation_audit: dict[str, Any] | None = None


@dataclass
class MultiTurnEvaluationConfig:
    """User-selected inputs for one multi-turn evaluation run."""

    dataset_path: Path
    mode: Mode = "fixture"
    fixture_path: Path | None = None
    output_dir: Path = DEFAULT_OUTPUT_DIR
    run_name: str | None = None
    openrouter: OpenRouterSettings | None = None
    resume_from: Path | None = None
    concurrency: int = DEFAULT_CONCURRENCY
    metrics: tuple[str, ...] | None = None
    ocr_cache_dir: Path | None = None
    corpus_path: Path | None = None
    output_formats: tuple[str, ...] = DEFAULT_OUTPUT_FORMATS


def is_non_evaluative_turn(turn: TurnSample) -> bool:
    """Return True when a turn is explicitly excluded from per-turn RAG scoring."""
    if turn.metadata.get("evaluate_rag") is False:
        return True
    return (
        turn.reference is None
        and str(turn.metadata.get("turn_type") or "") in NON_EVALUATIVE_TURN_TYPES
    )
