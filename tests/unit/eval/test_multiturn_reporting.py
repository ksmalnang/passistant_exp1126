"""Unit tests for multi-turn aggregation (macro vs micro), breakdowns, CSV, and Markdown."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

from src.eval.models import RunContext
from src.eval.multiturn.models import (
    ConversationResult,
    ConversationSample,
    MultiTurnEvaluationConfig,
    TurnResult,
    TurnSample,
)
from src.eval.multiturn.reporting import (
    aggregate_multiturn_scores,
    build_multiturn_report,
    render_multiturn_markdown,
    write_multiturn_report,
)


def _sample_results() -> list[ConversationResult]:
    # Conversation 1: 3 turns (scores 1.0, 1.0, 1.0 -> conv mean = 1.0)
    c1 = ConversationSample(
        id="c1",
        turns=(
            TurnSample(
                user_input="Q1",
                reference="R1",
                metadata={"turn_type": "initial", "answerable": True},
            ),
            TurnSample(
                user_input="Q2",
                reference="R2",
                metadata={"turn_type": "follow_up", "answerable": True},
            ),
            TurnSample(
                user_input="Q3",
                reference="R3",
                metadata={"turn_type": "follow_up", "answerable": True},
            ),
        ),
        metadata={"category": "follow_up", "topic": "kurikulum", "dataset_version": "v1"},
    )
    r1 = ConversationResult(
        conversation=c1,
        goal_accuracy_mode="with_reference",
        scores={"agent_goal_accuracy": 1.0},
        skipped={"topic_adherence(mode=f1)": "No reference_topics"},
        turns=[
            TurnResult(
                turn_index=i,
                turn=c1.turns[i - 1],
                response=f"A{i}",
                retrieved_contexts=["ctx"],
                intent="query_document",
                resolved_query=f"rq{i}",
                follow_up=(i > 1),
                scores={"faithfulness": 1.0},
            )
            for i in (1, 2, 3)
        ],
    )

    # Conversation 2: 1 turn (score 0.0 -> conv mean = 0.0)
    # Macro mean = (1.0 + 0.0) / 2 = 0.5; Micro mean = (1 + 1 + 1 + 0) / 4 = 0.75
    c2 = ConversationSample(
        id="c2",
        turns=(
            TurnSample(
                user_input="Q4",
                reference="R4",
                metadata={"turn_type": "initial", "answerable": False},
            ),
        ),
        metadata={"category": "unanswerable", "topic": "cuti", "dataset_version": "v1"},
    )
    r2 = ConversationResult(
        conversation=c2,
        goal_accuracy_mode="without_reference",
        scores={"agent_goal_accuracy": 0.0},
        skipped={"topic_adherence(mode=f1)": "No reference_topics"},
        turns=[
            TurnResult(
                turn_index=1,
                turn=c2.turns[0],
                response="A4",
                retrieved_contexts=["ctx"],
                intent="query_document",
                scores={"faithfulness": 0.0},
                skipped={"context_recall": "Unanswerable turn"},
            )
        ],
    )
    return [r1, r2]


def test_macro_vs_micro_aggregation_and_skipped_counts() -> None:
    agg = aggregate_multiturn_scores(
        _sample_results(),
        selected_turn_columns=("faithfulness", "context_recall"),
        selected_conversation_columns=("agent_goal_accuracy", "topic_adherence(mode=f1)"),
    )
    assert agg["conversation_count"] == 2
    assert agg["turn_count"] == 4
    assert agg["turn_metrics_macro"]["faithfulness"] == {
        "mean": 0.5,
        "scored": 2,
        "skipped": 0,
        "failed": 0,
    }
    assert agg["turn_metrics_micro"]["faithfulness"] == {
        "mean": 0.75,
        "scored": 4,
        "skipped": 0,
        "failed": 0,
    }
    assert agg["turn_metrics_micro"]["context_recall"] == {
        "mean": None,
        "scored": 0,
        "skipped": 1,
        "failed": 0,
    }
    assert agg["conversation_metrics"]["topic_adherence(mode=f1)"] == {
        "mean": None,
        "scored": 0,
        "skipped": 2,
        "failed": 0,
    }
    assert agg["metrics"]["faithfulness"]["mean"] == 0.5
    assert agg["metrics"]["agent_goal_accuracy"]["mean"] == 0.5


def test_build_and_write_multiturn_report_all_formats(tmp_path: Path) -> None:
    config = MultiTurnEvaluationConfig(
        dataset_path=tmp_path / "mt.jsonl",
        mode="fixture",
        output_dir=tmp_path / "out",
        run_name="run_mt",
        output_formats=("json", "csv", "markdown"),
    )
    context = RunContext(
        strategy="reranker",
        top_k=5,
        judge_model="judge-model",
        embedding_model="embed-model",
        pipeline_model="none",
        started_at=datetime(2026, 12, 23, 8, 0, tzinfo=UTC),
        duration_seconds=12.3,
        total_samples=2,
    )
    report = build_multiturn_report(
        config,
        _sample_results(),
        {"request_count": 4, "total_tokens": 500, "cost_usd": 0.01},
        context,
        selected_turn_columns=("faithfulness", "context_recall"),
        selected_conversation_columns=("agent_goal_accuracy", "topic_adherence(mode=f1)"),
    )
    paths = write_multiturn_report(report, config)

    assert set(paths) == {"json", "csv", "markdown"}
    saved_json = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert saved_json["evaluation_type"] == "multi_turn"
    assert set(saved_json["breakdown"]["conversation"]) == {"category", "topic", "dataset_version"}
    assert set(saved_json["breakdown"]["turn"]) == {"turn_index", "turn_type", "answerable"}
    assert saved_json["breakdown"]["turn"]["turn_index"]["1"]["turn_count"] == 2
    assert saved_json["breakdown"]["turn"]["turn_index"]["2"]["turn_count"] == 1

    with open(paths["csv"], encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert rows[0]["conversation_id"] == "c1"
    assert rows[0]["conv_agent_goal_accuracy"] == "1.0"
    assert "conv:topic_adherence(mode=f1)" in rows[0]["skipped_metrics"]
    assert "context_recall" in rows[3]["skipped_metrics"]

    md = render_multiturn_markdown(saved_json)
    assert "Conversation-level metrics" in md
    assert "Per-turn RAG metrics (Macro vs Micro)" in md
    assert "Turn breakdown by turn_index" in md
    assert "topic_adherence(mode=f1)" in md
