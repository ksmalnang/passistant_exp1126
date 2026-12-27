"""Unit tests for multi-turn RAGAS evaluation, skipping, partial resume, and CLI parsing."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import src.eval  # noqa: F401
from src.eval.cli import parse_args
from src.eval.models import OpenRouterSettings
from src.eval.multiturn.dataset import write_multiturn_dataset
from src.eval.multiturn.evaluate import run_multiturn_evaluation
from src.eval.multiturn.models import (
    ConversationResult,
    ConversationSample,
    MultiTurnEvaluationConfig,
    TurnResult,
    TurnSample,
)
from src.eval.multiturn.pipeline import UPSTREAM_FAILURE_REASON


class _FakeOutcome:
    def __init__(self, dataset: Any, scores: list[dict[str, float]]) -> None:
        self._dataset = dataset
        self._scores = scores

    def to_pandas(self) -> pd.DataFrame:
        return pd.concat([self._dataset.to_pandas(), pd.DataFrame(self._scores)], axis=1)


def _metric_col(metric: Any) -> str:
    mode = getattr(metric, "mode", None)
    return f"{metric.name}(mode={mode})" if mode is not None else str(metric.name)


async def test_multiturn_evaluation_scores_skips_and_preserves_all_skipped_topic_adherence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversations = [
        ConversationSample(
            id="c_01",
            turns=(
                TurnSample(user_input="Halo!", metadata={"turn_type": "greeting"}),
                TurnSample(
                    user_input="Berapa SKS semester 3?",
                    reference="18 SKS.",
                    reference_contexts=("Total 18 SKS.",),
                    metadata={"turn_type": "initial", "answerable": True},
                ),
                TurnSample(
                    user_input="Cek NIM saya dong",
                    reference="Data NIM pribadi tidak tersedia.",
                    metadata={"turn_type": "unanswerable", "answerable": False},
                ),
            ),
            reference="Mahasiswa tahu SKS dan sistem menolak akses NIM pribadi.",
            metadata={"category": "mixed", "topic": "kurikulum", "dataset_version": "v1"},
        ),
        ConversationSample(
            id="c_02",
            turns=(
                TurnSample(
                    user_input="Apa syarat PRS?",
                    reference="Sesuai kalender akademik.",
                    metadata={"turn_type": "initial", "answerable": True},
                ),
            ),
            # No conversation reference -> auto-falls back to AgentGoalAccuracyWithoutReference.
            metadata={"category": "simple", "topic": "perwalian", "dataset_version": "v1"},
        ),
    ]
    dataset_path = tmp_path / "mt.jsonl"
    write_multiturn_dataset(dataset_path, conversations)

    fixture_path = tmp_path / "mt.responses.json"
    fixture_path.write_text(
        json.dumps(
            {
                "c_01": {
                    "turns": [
                        {"response": "Halo juga!", "retrieved_contexts": []},
                        {"response": "Total 18 SKS [1].", "retrieved_contexts": ["Total 18 SKS."]},
                        {"response": "Maaf tidak ada akses NIM.", "retrieved_contexts": []},
                    ]
                },
                "c_02": {
                    "turns": [
                        # Empty retrieved_contexts on answerable=true -> faithfulness skipped, no NaN!
                        {"response": "Tidak ditemukan.", "retrieved_contexts": []},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )

    seen_calls: list[tuple[str, list[str]]] = []

    async def fake_aevaluate(*, dataset: Any, metrics: list[Any], **_: Any) -> _FakeOutcome:
        sample = dataset.samples[0]
        kind = "multi" if isinstance(sample.user_input, list) else "single"
        cols = [_metric_col(m) for m in metrics]
        seen_calls.append((kind, cols))
        return _FakeOutcome(dataset=dataset, scores=[dict.fromkeys(cols, 0.8)])

    monkeypatch.setattr("ragas.aevaluate", fake_aevaluate)

    config = MultiTurnEvaluationConfig(
        dataset_path=dataset_path,
        mode="fixture",
        fixture_path=fixture_path,
        output_dir=tmp_path / "reports",
        run_name="mt_skips",
        openrouter=OpenRouterSettings(api_key="test-key"),
        metrics=("ragas",),
    )
    report = await run_multiturn_evaluation(config)

    agg = report["aggregate"]
    # Neither conversation has reference_topics, yet topic_adherence MUST remain visible.
    assert agg["conversation_metrics"]["topic_adherence(mode=f1)"] == {
        "mean": None,
        "scored": 0,
        "skipped": 2,
        "failed": 0,
    }
    assert agg["conversation_metrics"]["agent_goal_accuracy"] == {
        "mean": 0.8,
        "scored": 2,
        "skipped": 0,
        "failed": 0,
    }
    assert report["conversations"][0]["goal_accuracy_mode"] == "with_reference"
    assert report["conversations"][1]["goal_accuracy_mode"] == "without_reference"

    # Turn 1 (greeting): all 3 turn RAGAS metrics skipped.
    # Turn 2 (answerable=true, non-empty ctx): all 3 scored.
    # Turn 3 (answerable=false, empty ctx): factual_correctness scored; context_recall & faithfulness skipped.
    # Conv 2 Turn 1 (answerable=true, empty ctx): context_recall & factual_correctness scored; faithfulness skipped.
    micro = agg["turn_metrics_micro"]
    assert micro["faithfulness"] == {"mean": 0.8, "scored": 1, "skipped": 3, "failed": 0}
    assert micro["context_recall"] == {"mean": 0.8, "scored": 2, "skipped": 2, "failed": 0}
    assert micro["factual_correctness(mode=f1)"] == {
        "mean": 0.8,
        "scored": 3,
        "skipped": 1,
        "failed": 0,
    }
    assert (
        report["conversations"][1]["turns"][0]["skipped"]["faithfulness"] == "No retrieved contexts"
    )
    assert any(kind == "multi" for kind, _ in seen_calls)


async def test_upstream_pipeline_failure_keeps_earlier_turn_scores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conv = ConversationSample(
        id="c_fail",
        turns=(
            TurnSample(user_input="Q1", reference="R1"),
            TurnSample(user_input="Q2", reference="R2"),
            TurnSample(user_input="Q3", reference="R3"),
        ),
        reference="Overall goal",
    )
    dataset_path = tmp_path / "mt.jsonl"
    write_multiturn_dataset(dataset_path, [conv])

    class FakeLivePipeline:
        def __init__(self, **_: Any) -> None:
            pass

        def initialize(self) -> None:
            pass

        async def run_one(self, conversation: ConversationSample) -> ConversationResult:
            return ConversationResult(
                conversation=conversation,
                turns=[
                    TurnResult(
                        turn_index=1,
                        turn=conversation.turns[0],
                        response="Ans 1",
                        retrieved_contexts=["ctx 1"],
                    ),
                    TurnResult(
                        turn_index=2,
                        turn=conversation.turns[1],
                        response="",
                        retrieved_contexts=[],
                        failures={"pipeline": "Backend timeout"},
                    ),
                    TurnResult(
                        turn_index=3,
                        turn=conversation.turns[2],
                        response="",
                        retrieved_contexts=[],
                        failures={"pipeline": UPSTREAM_FAILURE_REASON},
                    ),
                ],
            )

    async def fake_aevaluate(*, dataset: Any, metrics: list[Any], **_: Any) -> _FakeOutcome:
        return _FakeOutcome(dataset=dataset, scores=[{_metric_col(m): 0.9 for m in metrics}])

    monkeypatch.setattr("src.eval.multiturn.evaluate.MultiTurnLivePipeline", FakeLivePipeline)
    monkeypatch.setattr(
        "src.eval.multiturn.evaluate._index_info", lambda *a, **kw: ("col", 10, None)
    )
    monkeypatch.setattr("ragas.aevaluate", fake_aevaluate)

    config = MultiTurnEvaluationConfig(
        dataset_path=dataset_path,
        mode="live",
        output_dir=tmp_path / "reports",
        run_name="upstream_abort",
        openrouter=OpenRouterSettings(api_key="test-key"),
        metrics=("faithfulness", "agent_goal_accuracy"),
    )
    report = await run_multiturn_evaluation(config)
    turns = report["conversations"][0]["turns"]

    # Turn 1 succeeded and kept its per-turn faithfulness score!
    assert turns[0]["scores"]["faithfulness"] == 0.9
    # Turn 2 & Turn 3 failed due to pipeline & upstream failure.
    assert turns[1]["failures"]["faithfulness"] == "Skipped due to pipeline failure"
    assert turns[2]["failures"]["faithfulness"] == UPSTREAM_FAILURE_REASON
    # Conversation-level metric skipped due to incomplete conversation.
    assert (
        report["conversations"][0]["failures"]["agent_goal_accuracy"]
        == "Skipped due to pipeline failure"
    )
    assert report["aggregate"]["conversation_metrics"]["agent_goal_accuracy"] == {
        "mean": None,
        "scored": 0,
        "skipped": 0,
        "failed": 1,
    }


async def test_partial_resume_skips_already_scored_turns_and_retries_failed_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conv = ConversationSample(
        id="c_resume",
        turns=(
            TurnSample(user_input="Q1", reference="R1"),
            TurnSample(user_input="Q2", reference="R2"),
        ),
        reference="Goal",
    )
    dataset_path = tmp_path / "mt.jsonl"
    write_multiturn_dataset(dataset_path, [conv])
    fixture_path = tmp_path / "mt.responses.json"
    fixture_path.write_text(
        json.dumps(
            {
                "c_resume": {
                    "turns": [
                        {"response": "Ans 1", "retrieved_contexts": ["ctx 1"]},
                        {"response": "Ans 2", "retrieved_contexts": ["ctx 2"]},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    # First run: Turn 1 succeeds, Turn 2 fails judge (NaN).
    first_pass = True

    async def fake_aevaluate_first(*, dataset: Any, metrics: list[Any], **_: Any) -> _FakeOutcome:
        sample = dataset.samples[0]
        if not isinstance(sample.user_input, list) and "Q2" in sample.user_input and first_pass:
            return _FakeOutcome(
                dataset=dataset, scores=[{_metric_col(m): float("nan") for m in metrics}]
            )
        return _FakeOutcome(dataset=dataset, scores=[{_metric_col(m): 0.75 for m in metrics}])

    monkeypatch.setattr("ragas.aevaluate", fake_aevaluate_first)
    config1 = MultiTurnEvaluationConfig(
        dataset_path=dataset_path,
        mode="fixture",
        fixture_path=fixture_path,
        output_dir=tmp_path / "reports",
        run_name="resume_test",
        openrouter=OpenRouterSettings(api_key="test-key"),
        metrics=("faithfulness", "agent_goal_accuracy"),
    )
    report1 = await run_multiturn_evaluation(config1)
    assert report1["conversations"][0]["turns"][0]["scores"]["faithfulness"] == 0.75
    assert "faithfulness" in report1["conversations"][0]["turns"][1]["failures"]
    assert report1["conversations"][0]["scores"]["agent_goal_accuracy"] == 0.75

    # Resume from completed JSON report: only Turn 2 faithfulness should call judge!
    first_pass = False
    resumed_calls: list[str] = []

    async def fake_aevaluate_resume(*, dataset: Any, metrics: list[Any], **_: Any) -> _FakeOutcome:
        sample = dataset.samples[0]
        resumed_calls.append(
            "multi" if isinstance(sample.user_input, list) else str(sample.user_input)
        )
        return _FakeOutcome(dataset=dataset, scores=[{_metric_col(m): 0.9 for m in metrics}])

    monkeypatch.setattr("ragas.aevaluate", fake_aevaluate_resume)
    config2 = MultiTurnEvaluationConfig(
        dataset_path=dataset_path,
        mode="fixture",
        fixture_path=fixture_path,
        output_dir=tmp_path / "reports",
        resume_from=Path(report1["artifacts"]["json"]),
        openrouter=OpenRouterSettings(api_key="test-key"),
        metrics=("faithfulness", "agent_goal_accuracy"),
    )
    report2 = await run_multiturn_evaluation(config2)
    assert len(resumed_calls) == 1
    assert "Q2" in resumed_calls[0]
    assert report2["conversations"][0]["turns"][0]["scores"]["faithfulness"] == 0.75
    assert report2["conversations"][0]["turns"][1]["scores"]["faithfulness"] == 0.9
    assert report2["conversations"][0]["scores"]["agent_goal_accuracy"] == 0.75


async def test_interrupt_writes_partial_report_and_keeps_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversations = [
        ConversationSample(id=f"c_{i}", turns=(TurnSample(user_input=f"Q{i}", reference=f"R{i}"),))
        for i in (1, 2)
    ]
    dataset_path = tmp_path / "mt.jsonl"
    write_multiturn_dataset(dataset_path, conversations)
    fixture_path = tmp_path / "mt.responses.json"
    fixture_path.write_text(
        json.dumps(
            {
                c.id: {"turns": [{"response": "Ans", "retrieved_contexts": ["ctx"]}]}
                for c in conversations
            }
        ),
        encoding="utf-8",
    )

    stop_event = threading.Event()

    async def fake_aevaluate(*, dataset: Any, metrics: list[Any], **_: Any) -> _FakeOutcome:
        stop_event.set()
        return _FakeOutcome(dataset=dataset, scores=[{_metric_col(m): 1.0 for m in metrics}])

    monkeypatch.setattr("ragas.aevaluate", fake_aevaluate)
    config = MultiTurnEvaluationConfig(
        dataset_path=dataset_path,
        mode="fixture",
        fixture_path=fixture_path,
        output_dir=tmp_path / "reports",
        run_name="interrupted_mt",
        concurrency=1,
        openrouter=OpenRouterSettings(api_key="test-key"),
        metrics=("faithfulness",),
    )
    report = await run_multiturn_evaluation(config, stop_event=stop_event)
    assert report["run"]["status"] == "interrupted"
    assert report["run"]["dataset"]["conversation_count"] == 1
    assert report["run"]["dataset"]["total_conversations"] == 2
    assert Path(report["artifacts"]["checkpoint"]).exists()


def test_cli_parses_all_multiturn_subcommands() -> None:
    val = parse_args(["validate-multiturn", "--dataset", "mt.jsonl"])
    assert val.command == "validate-multiturn"

    ev = parse_args(
        [
            "evaluate-multiturn",
            "--dataset",
            "mt.jsonl",
            "--mode",
            "fixture",
            "--fixture",
            "turns.jsonl",
            "--metrics",
            "ragas_turn",
            "agent_goal_accuracy_with_ref",
            "topic_adherence",
            "--formats",
            "all",
        ]
    )
    assert ev.command == "evaluate-multiturn"
    assert ev.metrics == ["ragas_turn", "agent_goal_accuracy_with_ref", "topic_adherence"]

    cmp_args = parse_args(["compare-multiturn", "r1.json", "r2.json", "--formats", "markdown"])
    assert cmp_args.command == "compare-multiturn"
    assert len(cmp_args.reports) == 2

    sw = parse_args(
        ["sweep-multiturn", "--dataset", "mt.jsonl", "--strategies", "similarity", "rrf"]
    )
    assert sw.command == "sweep-multiturn"
    assert sw.strategies == ["similarity", "rrf"]
