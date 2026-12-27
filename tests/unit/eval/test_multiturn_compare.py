"""Unit tests for multi-turn report comparison and strategy sweep."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.eval.multiturn.compare import (
    build_multiturn_comparison,
    load_multiturn_reports,
    render_multiturn_comparison_markdown,
    sweep_multiturn_strategies,
    write_multiturn_comparison,
)


def _report_payload(
    *,
    strategy: str,
    started_at: str,
    goal: float,
    faithfulness: float,
    top_k: int = 5,
    judge: str = "judge-a",
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "evaluation_type": "multi_turn",
        "run": {
            "name": f"run_{strategy}",
            "started_at": started_at,
            "dataset": {
                "name": "mt.jsonl",
                "path": "tests/fixtures/eval/mt.jsonl",
                "conversation_count": 6,
                "turn_count": 14,
            },
            "retrieval": {"strategy": strategy, "top_k": top_k},
            "models": {"judge": judge, "embedding": "emb", "pipeline": "llm"},
        },
        "aggregate": {
            "conversation_count": 6,
            "turn_count": 14,
            "metrics": {
                "agent_goal_accuracy": {"mean": goal, "scored": 6, "skipped": 0, "failed": 0},
                "faithfulness": {"mean": faithfulness, "scored": 6, "skipped": 0, "failed": 0},
            },
            "turn_metrics_micro": {
                "faithfulness": {"mean": faithfulness, "scored": 12, "skipped": 2, "failed": 0},
            },
        },
    }


def test_load_multiturn_reports_rejects_single_turn_report(tmp_path: Path) -> None:
    single = tmp_path / "single.json"
    single.write_text(
        json.dumps({"schema_version": 1, "run": {}, "aggregate": {}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="not a multi-turn"):
        load_multiturn_reports([single])


def test_build_and_write_multiturn_comparison(tmp_path: Path) -> None:
    p_sim = tmp_path / "sim.json"
    p_rerank = tmp_path / "rerank.json"
    p_sim.write_text(
        json.dumps(
            _report_payload(
                strategy="similarity",
                started_at="2026-12-23T08:00:00+00:00",
                goal=0.6,
                faithfulness=0.7,
            )
        ),
        encoding="utf-8",
    )
    p_rerank.write_text(
        json.dumps(
            _report_payload(
                strategy="reranker",
                started_at="2026-12-23T08:05:00+00:00",
                goal=0.85,
                faithfulness=0.9,
                top_k=8,
            )
        ),
        encoding="utf-8",
    )

    reports = load_multiturn_reports([p_sim, p_rerank])
    comparison = build_multiturn_comparison(reports)
    entry = comparison["datasets"][0]
    assert entry["best"] == {"agent_goal_accuracy": "reranker", "faithfulness": "reranker"}
    assert entry["delta_vs_baseline"]["baseline"] == "similarity"
    assert entry["delta_vs_baseline"]["strategies"]["reranker"]["agent_goal_accuracy"] == 0.25
    assert any("top_k" in warning for warning in entry["warnings"])

    paths = write_multiturn_comparison(
        comparison, tmp_path / "cmp", name="mt_cmp", formats=("json", "csv", "markdown")
    )
    assert set(paths) == {"json", "csv", "markdown"}
    md = render_multiturn_comparison_markdown(comparison)
    assert "Multi-turn retrieval strategy comparison" in md
    assert "6 conversations, 14 turns" in md
    assert "+0.2500" in md


def test_sweep_multiturn_strategies_invokes_isolated_subprocesses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = tmp_path / "mt.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    calls: list[tuple[list[str], str]] = []

    def fake_run(cmd: list[str], *, env: dict[str, str], **_: Any) -> None:
        calls.append((cmd, env["RETRIEVAL_STRATEGY"]))

    monkeypatch.setattr("src.eval.multiturn.compare.subprocess.run", fake_run)
    report_paths = sweep_multiturn_strategies(
        dataset=dataset,
        strategies=("similarity", "rrf"),
        output_dir=tmp_path / "sweep_out",
        extra_args=("--concurrency", "2"),
    )
    assert len(report_paths) == 2
    assert [strategy for _, strategy in calls] == ["similarity", "rrf"]
    assert all("evaluate-multiturn" in cmd for cmd, _ in calls)
    assert all("--concurrency" in cmd for cmd, _ in calls)
