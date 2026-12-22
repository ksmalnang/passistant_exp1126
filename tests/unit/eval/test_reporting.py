"""Unit tests for report assembly and artifact writing."""

from __future__ import annotations

import csv
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.eval.models import (
    DEFAULT_OUTPUT_DIR,
    DatasetSample,
    EvaluationConfig,
    RunContext,
    SampleResult,
    resolve_output_dir,
)
from src.eval.reporting import build_report, render_markdown, write_report


def _result(
    sample_id: str,
    *,
    question_type: str,
    faithfulness: float | None,
) -> SampleResult:
    sample = DatasetSample(
        id=sample_id,
        user_input=f"Question {sample_id}?",
        reference="Reference answer.",
        metadata={"question_type": question_type, "topic": "skripsi"},
    )
    result = SampleResult(sample=sample, response="Model answer.", retrieved_contexts=["ctx"])
    result.scores["context_recall"] = 0.5
    if faithfulness is None:
        result.failures["faithfulness"] = "RAGAS returned no score"
    else:
        result.scores["faithfulness"] = faithfulness
    return result


def _report(results: list[SampleResult]) -> dict:
    config = EvaluationConfig(dataset_path=Path("tests/fixtures/example.jsonl"))
    context = RunContext(
        strategy="rrf",
        top_k=10,
        judge_model="judge-model",
        embedding_model="embedding-model",
        pipeline_model="pipeline-model",
        started_at=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
        duration_seconds=12.5,
    )
    return build_report(config, results, {"total_tokens": 10}, context)


def test_aggregate_ignores_missing_scores() -> None:
    report = _report(
        [
            _result("q_001", question_type="simple", faithfulness=1.0),
            _result("q_002", question_type="multi_doc", faithfulness=None),
        ]
    )

    aggregate = report["aggregate"]["metrics"]

    assert aggregate["faithfulness"] == {"mean": 1.0, "scored": 1}
    assert aggregate["context_recall"] == {"mean": 0.5, "scored": 2}


def test_breakdown_groups_by_metadata_value() -> None:
    report = _report(
        [
            _result("q_001", question_type="simple", faithfulness=1.0),
            _result("q_002", question_type="simple", faithfulness=0.5),
            _result("q_003", question_type="multi_doc", faithfulness=0.0),
        ]
    )

    breakdown = report["breakdown"]["question_type"]

    assert breakdown["simple"]["metrics"]["faithfulness"]["mean"] == 0.75
    assert breakdown["multi_doc"]["metrics"]["faithfulness"]["mean"] == 0.0


def test_write_report_defaults_to_json_only(tmp_path: Path) -> None:
    report = _report([_result("q_001", question_type="simple", faithfulness=1.0)])
    config = EvaluationConfig(
        dataset_path=Path("tests/fixtures/example.jsonl"),
        output_dir=tmp_path,
        run_name="json_only",
    )

    paths = write_report(report, config)

    assert set(paths) == {"json"}
    assert set(report["artifacts"]) == {"json"}
    assert paths["json"].exists()
    assert not (tmp_path / "json_only.csv").exists()
    assert not (tmp_path / "json_only.md").exists()


def test_markdown_and_csv_contain_the_metric_table(tmp_path: Path) -> None:
    report = _report([_result("q_001", question_type="simple", faithfulness=1.0)])

    markdown = render_markdown(report)
    assert "| faithfulness | 1.0000 | 1/1 |" in markdown

    config = EvaluationConfig(
        dataset_path=Path("tests/fixtures/example.jsonl"),
        output_dir=tmp_path,
        run_name="run1",
        output_formats=("json", "csv", "markdown"),
    )
    paths = write_report(report, config)

    assert paths["json"].exists() and paths["markdown"].exists() and paths["csv"].exists()
    rows = list(csv.DictReader(paths["csv"].open(encoding="utf-8")))
    assert rows[0]["id"] == "q_001"
    assert rows[0]["faithfulness"] == "1.0"


def test_metric_failed_on_every_sample_is_still_reported(tmp_path: Path) -> None:
    result = _result("q_001", question_type="simple", faithfulness=None)
    result.scores = {"context_recall": 0.5}
    report = _report([result])

    assert report["aggregate"]["metrics"]["faithfulness"] == {"mean": None, "scored": 0}
    assert "faithfulness" in render_markdown(report)

    config = EvaluationConfig(
        dataset_path=Path("tests/fixtures/example.jsonl"),
        output_dir=tmp_path,
        run_name="run2",
        output_formats=("csv",),
    )
    paths = write_report(report, config)
    assert paths["json"].exists() and "markdown" not in paths
    header = paths["csv"].read_text(encoding="utf-8").splitlines()[0]
    assert "faithfulness" in header


def test_aggregate_excludes_pipeline_failure_from_metric_columns(tmp_path: Path) -> None:
    ok = _result("q_001", question_type="simple", faithfulness=1.0)
    failed = SampleResult(
        sample=DatasetSample(
            id="q_002",
            user_input="Question q_002?",
            reference="Reference answer.",
            metadata={"question_type": "multi_doc", "topic": "skripsi"},
        ),
        response="",
        retrieved_contexts=[],
        failures={"pipeline": "timeout", "faithfulness": "Skipped due to pipeline failure"},
    )
    report = _report([ok, failed])

    assert "pipeline" not in report["aggregate"]["metrics"]
    assert report["aggregate"]["metrics"]["faithfulness"] == {"mean": 1.0, "scored": 1}

    config = EvaluationConfig(
        dataset_path=Path("tests/fixtures/example.jsonl"),
        output_dir=tmp_path,
        run_name="run3",
        output_formats=("all",),
    )
    rows = list(csv.DictReader(write_report(report, config)["csv"].open(encoding="utf-8")))
    assert "pipeline" not in rows[0]
    assert "pipeline" in rows[1]["failed_metrics"]


def test_resolve_output_dir_groups_default_reports_root_by_dataset_and_strategy(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[3]

    assert resolve_output_dir(DEFAULT_OUTPUT_DIR, dataset_name="20261213_221650.jsonl") == Path(
        "src/eval/reports/20261213_221650"
    )
    assert resolve_output_dir(
        DEFAULT_OUTPUT_DIR, dataset_name="20261213_221650", strategy="rrf"
    ) == Path("src/eval/reports/20261213_221650/rrf")
    assert (
        resolve_output_dir(
            repo_root / DEFAULT_OUTPUT_DIR, dataset_name="testset.jsonl", strategy="reranker"
        )
        == repo_root / DEFAULT_OUTPUT_DIR / "testset" / "reranker"
    )
    assert resolve_output_dir(tmp_path / "custom", dataset_name="testset", strategy="rrf") == (
        tmp_path / "custom"
    )
    nested = DEFAULT_OUTPUT_DIR / "testset"
    assert resolve_output_dir(nested, dataset_name="testset", strategy="rrf") == nested


def test_write_report_places_default_runs_inside_dataset_and_strategy_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = _report([_result("q_001", question_type="simple", faithfulness=1.0)])
    config = EvaluationConfig(dataset_path=Path("tests/fixtures/example.jsonl"), run_name="run_ts")

    with monkeypatch.context() as mp:
        mp.chdir(tmp_path.resolve())
        paths = write_report(report, config)

        assert paths["json"].parent == DEFAULT_OUTPUT_DIR / "example" / "rrf"
        assert set(paths) == {"json"}
        assert paths["json"].is_file()
        assert not (paths["json"].with_suffix(".csv")).exists()
        assert not (paths["json"].with_suffix(".md")).exists()
