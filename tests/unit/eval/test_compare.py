"""Unit tests for report comparison across retrieval strategies."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from src.eval.cli import _run_sweep, parse_args
from src.eval.compare import build_comparison, render_comparison_markdown, write_comparison
from src.eval.models import (
    DEFAULT_OUTPUT_DIR,
    DatasetSample,
    EvaluationConfig,
    RunContext,
    SampleResult,
)
from src.eval.reporting import build_report

STARTED = datetime(2026, 1, 1, tzinfo=UTC)


def _report(
    strategy: str,
    scores: dict[str, float],
    *,
    started_at: datetime = STARTED,
    top_k: int = 5,
    sample_count: int = 1,
) -> dict[str, Any]:
    results = []
    for index in range(sample_count):
        sample = DatasetSample(id=f"q{index}", user_input=f"Q{index}?", reference="A.")
        result = SampleResult(sample=sample, response="r", retrieved_contexts=["c"])
        result.scores = dict(scores)
        results.append(result)
    context = RunContext(
        strategy=strategy,
        top_k=top_k,
        judge_model="judge",
        embedding_model="embedding",
        pipeline_model="pipeline",
        started_at=started_at,
        duration_seconds=1.0,
    )
    return build_report(EvaluationConfig(dataset_path=Path("d.jsonl")), results, {}, context)


def test_best_strategy_and_delta_against_baseline() -> None:
    comparison = build_comparison(
        [
            _report("similarity", {"faithfulness": 0.5, "context_recall": 0.4}),
            _report("rrf", {"faithfulness": 0.8, "context_recall": 0.3}),
        ]
    )

    entry = comparison["datasets"][0]

    assert entry["best"]["faithfulness"] == "rrf"
    assert entry["best"]["context_recall"] == "similarity"
    assert entry["delta_vs_baseline"]["baseline"] == "similarity"
    assert entry["delta_vs_baseline"]["strategies"]["rrf"]["faithfulness"] == 0.3


def test_latest_run_wins_and_refreshes_sample_count() -> None:
    comparison = build_comparison(
        [
            _report(
                "rrf",
                {"faithfulness": 0.1},
                started_at=datetime(2026, 1, 1, tzinfo=UTC),
                sample_count=1,
            ),
            _report(
                "rrf",
                {"faithfulness": 0.9},
                started_at=datetime(2026, 2, 1, tzinfo=UTC),
                sample_count=3,
            ),
        ]
    )

    entry = comparison["datasets"][0]

    assert entry["strategies"]["rrf"]["metrics"]["faithfulness"]["mean"] == 0.9
    assert entry["sample_count"] == 3


def test_warns_when_strategies_differ_on_settings() -> None:
    comparison = build_comparison(
        [
            _report("similarity", {"faithfulness": 0.5}, top_k=5),
            _report("rrf", {"faithfulness": 0.5}, top_k=10),
        ]
    )

    assert comparison["datasets"][0]["warnings"] == [
        "strategies differ on top_k: rrf=10, similarity=5"
    ]


def test_markdown_lists_every_strategy_column() -> None:
    markdown = render_comparison_markdown(
        build_comparison(
            [
                _report("similarity", {"faithfulness": 0.5, "context_recall": 0.4}),
                _report("reranker", {"faithfulness": 0.7, "context_recall": 0.6}),
            ]
        )
    )

    assert "| metric | similarity | reranker | best |" in markdown
    assert "### Delta vs similarity" in markdown


def test_groups_relative_and_absolute_paths_for_same_dataset() -> None:
    rel_path = Path("experiments/rag_evaluation/sample.jsonl")
    abs_path = Path(__file__).resolve().parents[3] / rel_path
    rel_report = _report("reranker", {"faithfulness": 0.9})
    rel_report["run"]["dataset"] = {
        "name": "sample.jsonl",
        "path": str(rel_path),
        "sample_count": 30,
    }
    abs_report = _report("similarity", {"faithfulness": 0.8})
    abs_report["run"]["dataset"] = {
        "name": "sample.jsonl",
        "path": str(abs_path),
        "sample_count": 30,
    }

    comparison = build_comparison([abs_report, rel_report])

    assert len(comparison["datasets"]) == 1
    entry = comparison["datasets"][0]
    assert set(entry["strategies"]) == {"similarity", "reranker"}
    assert entry["delta_vs_baseline"]["strategies"]["reranker"]["faithfulness"] == 0.1


def test_write_comparison_places_default_output_in_timestamp_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    comparison = build_comparison(
        [
            _report("similarity", {"faithfulness": 0.5}),
            _report("rrf", {"faithfulness": 0.8}),
        ]
    )

    with monkeypatch.context() as mp:
        mp.chdir(tmp_path.resolve())
        paths = write_comparison(comparison, DEFAULT_OUTPUT_DIR, name="cmp")

        assert paths["json"].parent.parent == DEFAULT_OUTPUT_DIR
        assert re.fullmatch(r"\d{12}", paths["json"].parent.name)
        assert paths["json"].is_file() and paths["csv"].is_file() and paths["markdown"].is_file()


def test_run_sweep_shares_single_timestamp_folder_between_strategies_and_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_output_dirs: list[Path] = []

    def fake_sweep_strategies(
        *,
        dataset: Path,  # noqa: ARG001
        strategies: list[str],
        output_dir: Path,
        extra_args: list[str],  # noqa: ARG001
    ) -> list[Path]:
        recorded_output_dirs.append(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for strategy in strategies:
            report_path = output_dir / f"{strategy}.json"
            report_path.write_text(
                json.dumps(_report(strategy, {"faithfulness": 0.7})),
                encoding="utf-8",
            )
            paths.append(report_path)
        return paths

    monkeypatch.setattr("src.eval.cli.repo_root", lambda: tmp_path)
    monkeypatch.setattr("src.eval.cli.sweep_strategies", fake_sweep_strategies)

    args = parse_args(
        [
            "sweep",
            "--dataset",
            "d.jsonl",
            "--strategies",
            "similarity",
            "rrf",
            "--name",
            "sweep_cmp",
        ]
    )
    _run_sweep(args)

    assert len(recorded_output_dirs) == 1
    sweep_dir = recorded_output_dirs[0]
    assert sweep_dir.parent == tmp_path / DEFAULT_OUTPUT_DIR
    assert re.fullmatch(r"\d{12}", sweep_dir.name)
    assert (sweep_dir / "sweep_cmp.json").is_file()
    assert (sweep_dir / "sweep_cmp.csv").is_file()
    assert (sweep_dir / "sweep_cmp.md").is_file()
