"""Unit tests for RAGAS evaluation, checkpointing, fail-fast 402, and Ctrl+C handling."""

from __future__ import annotations

import asyncio
import json
import signal
import threading
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import src.eval  # noqa: F401
from src.eval.checkpoint import load_checkpoint
from src.eval.cli import _install_interrupt_handler, _passthrough_args, parse_args
from src.eval.dataset import write_dataset
from src.eval.evaluate import build_metrics, run_evaluation
from src.eval.models import (
    DEFAULT_OUTPUT_DIR,
    DatasetSample,
    EvaluationConfig,
    OpenRouterSettings,
    SampleResult,
)


class _FakeOutcome:
    def __init__(self, dataset: Any, scores: list[dict[str, float]]) -> None:
        self._dataset = dataset
        self._scores = scores

    def to_pandas(self) -> pd.DataFrame:
        return pd.concat([self._dataset.to_pandas(), pd.DataFrame(self._scores)], axis=1)


def _write_fixture_inputs(tmp_path: Path, count: int = 2) -> tuple[Path, Path]:
    samples = [
        DatasetSample(
            id=f"q_{i:03d}",
            user_input=f"Pertanyaan {i}?",
            reference=f"Jawaban {i}.",
        )
        for i in range(1, count + 1)
    ]
    dataset_path = tmp_path / "testset.jsonl"
    write_dataset(dataset_path, samples)

    fixture_path = tmp_path / "testset.responses.json"
    fixture_path.write_text(
        json.dumps(
            {
                sample.id: {
                    "response": f"Kandidat {index} [1].",
                    "retrieved_contexts": [f"ctx {index}"],
                }
                for index, sample in enumerate(samples, start=1)
            }
        ),
        encoding="utf-8",
    )
    return dataset_path, fixture_path


async def test_run_evaluation_preserves_metrics_that_fail_on_every_sample(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, fixture_path = _write_fixture_inputs(tmp_path, count=2)
    by_input = {
        "Pertanyaan 1?": {
            "faithfulness": float("nan"),
            "context_recall": 0.5,
            "factual_correctness(mode=f1)": 0.75,
        },
        "Pertanyaan 2?": {
            "faithfulness": float("nan"),
            "context_recall": 1.0,
            "factual_correctness(mode=f1)": float("nan"),
        },
    }

    async def fake_aevaluate(*, dataset: Any, **_: Any) -> _FakeOutcome:
        return _FakeOutcome(
            dataset=dataset,
            scores=[by_input[sample.user_input] for sample in dataset.samples],
        )

    monkeypatch.setattr("ragas.aevaluate", fake_aevaluate)

    config = EvaluationConfig(
        dataset_path=dataset_path,
        mode="fixture",
        fixture_path=fixture_path,
        output_dir=tmp_path / "reports",
        run_name="all_failed_metric",
        openrouter=OpenRouterSettings(api_key="test-key"),
    )
    report = await run_evaluation(config)

    metrics = report["aggregate"]["metrics"]
    assert report["run"]["status"] == "completed"
    assert metrics["faithfulness"] == {"mean": None, "scored": 0}
    assert metrics["context_recall"] == {"mean": 0.75, "scored": 2}
    assert metrics["factual_correctness(mode=f1)"] == {"mean": 0.75, "scored": 1}
    assert report["samples"][0]["failures"] == {"faithfulness": "RAGAS returned no score"}
    assert report["samples"][1]["failures"] == {
        "faithfulness": "RAGAS returned no score",
        "factual_correctness(mode=f1)": "RAGAS returned no score",
    }
    assert not (tmp_path / "reports" / "all_failed_metric.checkpoint.jsonl").exists()


async def test_run_evaluation_rejects_out_of_order_ragas_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, fixture_path = _write_fixture_inputs(tmp_path, count=2)

    class WrongInputOutcome:
        def to_pandas(self) -> pd.DataFrame:
            return pd.DataFrame([{"user_input": "Pertanyaan 999?", "faithfulness": 1.0}])

    async def fake_aevaluate(**_: Any) -> WrongInputOutcome:
        return WrongInputOutcome()

    monkeypatch.setattr("ragas.aevaluate", fake_aevaluate)

    config = EvaluationConfig(
        dataset_path=dataset_path,
        mode="fixture",
        fixture_path=fixture_path,
        output_dir=tmp_path / "reports",
        run_name="reordered",
        openrouter=OpenRouterSettings(api_key="test-key"),
    )
    with pytest.raises(RuntimeError, match="out of order"):
        await run_evaluation(config)


async def test_run_evaluation_skips_judge_for_pipeline_failed_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, _ = _write_fixture_inputs(tmp_path, count=2)
    seen_inputs: list[str] = []

    class FakeLivePipeline:
        def __init__(self, **_: Any) -> None:
            pass

        def initialize(self) -> None:
            pass

        async def run_one(self, sample: DatasetSample) -> SampleResult:
            if sample.id == "q_001":
                return SampleResult(
                    sample=sample, response="Jawaban satu.", retrieved_contexts=["ctx 1"]
                )
            return SampleResult(
                sample=sample,
                response="",
                retrieved_contexts=[],
                failures={"pipeline": "provider timeout"},
            )

    async def fake_aevaluate(*, dataset: Any, **_: Any) -> _FakeOutcome:
        seen_inputs.extend(sample.user_input for sample in dataset.samples)
        return _FakeOutcome(
            dataset=dataset,
            scores=[
                {
                    "faithfulness": 0.9,
                    "context_recall": 0.8,
                    "factual_correctness(mode=f1)": 0.7,
                }
            ],
        )

    monkeypatch.setattr("src.eval.evaluate._index_info", lambda *_, **__: ("col", 10, None))
    monkeypatch.setattr("src.eval.evaluate.LivePipeline", FakeLivePipeline)
    monkeypatch.setattr("ragas.aevaluate", fake_aevaluate)

    config = EvaluationConfig(
        dataset_path=dataset_path,
        mode="live",
        output_dir=tmp_path / "reports",
        run_name="partial_pipeline_failure",
        openrouter=OpenRouterSettings(api_key="test-key"),
    )
    report = await run_evaluation(config)

    assert seen_inputs == ["Pertanyaan 1?"]
    metrics = report["aggregate"]["metrics"]
    assert "pipeline" not in metrics
    assert metrics["faithfulness"] == {"mean": 0.9, "scored": 1}
    assert metrics["context_recall"] == {"mean": 0.8, "scored": 1}
    assert metrics["factual_correctness(mode=f1)"] == {"mean": 0.7, "scored": 1}
    assert report["samples"][1]["failures"] == {
        "pipeline": "provider timeout",
        "faithfulness": "Skipped due to pipeline failure",
        "context_recall": "Skipped due to pipeline failure",
        "factual_correctness(mode=f1)": "Skipped due to pipeline failure",
    }


async def test_run_evaluation_skips_ragas_when_all_samples_fail_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, _ = _write_fixture_inputs(tmp_path, count=2)

    class FakeLivePipeline:
        def __init__(self, **_: Any) -> None:
            pass

        def initialize(self) -> None:
            pass

        async def run_one(self, sample: DatasetSample) -> SampleResult:
            return SampleResult(
                sample=sample,
                response="",
                retrieved_contexts=[],
                failures={"pipeline": "qdrant down"},
            )

    async def fail_if_called(**_: Any) -> Any:
        raise AssertionError("aevaluate should not run when every sample failed in pipeline")

    monkeypatch.setattr("src.eval.evaluate._index_info", lambda *_, **__: ("col", 10, None))
    monkeypatch.setattr("src.eval.evaluate.LivePipeline", FakeLivePipeline)
    monkeypatch.setattr("ragas.aevaluate", fail_if_called)

    config = EvaluationConfig(
        dataset_path=dataset_path,
        mode="live",
        output_dir=tmp_path / "reports",
        run_name="all_pipeline_failed",
        openrouter=OpenRouterSettings(api_key="test-key"),
    )
    report = await run_evaluation(config)

    metrics = report["aggregate"]["metrics"]
    assert "pipeline" not in metrics
    assert metrics == {
        "context_recall": {"mean": None, "scored": 0},
        "factual_correctness(mode=f1)": {"mean": None, "scored": 0},
        "faithfulness": {"mean": None, "scored": 0},
    }


async def test_run_evaluation_stops_fast_on_insufficient_credits_and_saves_partial_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, fixture_path = _write_fixture_inputs(tmp_path, count=3)
    scored_inputs: list[str] = []

    async def fake_aevaluate(*, dataset: Any, llm: Any, **_: Any) -> _FakeOutcome:
        question = dataset.samples[0].user_input
        scored_inputs.append(question)
        if question == "Pertanyaan 1?":
            llm.client.usage.chat_requests += 3
            llm.client.usage.total_tokens += 150
            llm.client.usage.cost_usd += 0.01
            return _FakeOutcome(
                dataset=dataset,
                scores=[
                    {
                        "faithfulness": 0.8,
                        "context_recall": 0.9,
                        "factual_correctness(mode=f1)": 0.7,
                    }
                ],
            )
        llm.client.credits_exhausted = "HTTP 402: Insufficient credits"
        return _FakeOutcome(
            dataset=dataset,
            scores=[
                {
                    "faithfulness": float("nan"),
                    "context_recall": float("nan"),
                    "factual_correctness(mode=f1)": float("nan"),
                }
            ],
        )

    monkeypatch.setattr("ragas.aevaluate", fake_aevaluate)

    config = EvaluationConfig(
        dataset_path=dataset_path,
        mode="fixture",
        fixture_path=fixture_path,
        output_dir=tmp_path / "reports",
        run_name="broke_mid_run",
        openrouter=OpenRouterSettings(api_key="test-key"),
    )
    report = await run_evaluation(config)

    assert scored_inputs == ["Pertanyaan 1?", "Pertanyaan 2?"]
    assert report["run"]["status"] == "insufficient_credits"
    assert report["run"]["dataset"]["sample_count"] == 1
    assert report["run"]["dataset"]["total_samples"] == 3
    assert report["aggregate"]["metrics"]["faithfulness"] == {"mean": 0.8, "scored": 1}
    assert Path(report["artifacts"]["json"]).is_file()
    checkpoint = Path(report["artifacts"]["checkpoint"])
    assert checkpoint.is_file()
    assert list(load_checkpoint(checkpoint)[0]) == ["q_001"]


async def test_run_evaluation_saves_partial_report_and_resumes_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, fixture_path = _write_fixture_inputs(tmp_path, count=3)
    stop_event = threading.Event()
    first_run_inputs: list[str] = []

    async def interrupt_after_first(*, dataset: Any, llm: Any, **_: Any) -> _FakeOutcome:
        question = dataset.samples[0].user_input
        first_run_inputs.append(question)
        llm.client.usage.chat_requests += 2
        llm.client.usage.total_tokens += 100
        llm.client.usage.cost_usd += 0.005
        stop_event.set()
        return _FakeOutcome(
            dataset=dataset,
            scores=[
                {
                    "faithfulness": 1.0,
                    "context_recall": 0.5,
                    "factual_correctness(mode=f1)": 0.6,
                }
            ],
        )

    monkeypatch.setattr("ragas.aevaluate", interrupt_after_first)

    partial = await run_evaluation(
        EvaluationConfig(
            dataset_path=dataset_path,
            mode="fixture",
            fixture_path=fixture_path,
            output_dir=tmp_path / "reports",
            run_name="resumable_run",
            openrouter=OpenRouterSettings(api_key="test-key"),
        ),
        stop_event=stop_event,
    )

    assert first_run_inputs == ["Pertanyaan 1?"]
    assert partial["run"]["status"] == "interrupted"
    assert partial["run"]["dataset"]["sample_count"] == 1
    assert partial["run"]["dataset"]["total_samples"] == 3
    checkpoint_path = Path(partial["artifacts"]["checkpoint"])
    assert checkpoint_path.is_file()

    resumed_inputs: list[str] = []

    async def complete_remaining(*, dataset: Any, llm: Any, **_: Any) -> _FakeOutcome:
        resumed_inputs.append(dataset.samples[0].user_input)
        llm.client.usage.chat_requests += 2
        llm.client.usage.total_tokens += 100
        llm.client.usage.cost_usd += 0.005
        return _FakeOutcome(
            dataset=dataset,
            scores=[
                {
                    "faithfulness": 0.5,
                    "context_recall": 1.0,
                    "factual_correctness(mode=f1)": 0.9,
                }
            ],
        )

    monkeypatch.setattr("ragas.aevaluate", complete_remaining)

    final = await run_evaluation(
        EvaluationConfig(
            dataset_path=dataset_path,
            mode="fixture",
            fixture_path=fixture_path,
            output_dir=tmp_path / "reports",
            resume_from=checkpoint_path,
            openrouter=OpenRouterSettings(api_key="test-key"),
        )
    )

    assert resumed_inputs == ["Pertanyaan 2?", "Pertanyaan 3?"]
    assert final["run"]["name"] == "resumable_run"
    assert final["run"]["status"] == "completed"
    assert final["run"]["dataset"]["sample_count"] == 3
    assert final["run"]["dataset"]["total_samples"] == 3
    assert final["aggregate"]["metrics"]["faithfulness"] == {"mean": 0.6667, "scored": 3}
    assert final["usage"]["chat_requests"] == 6
    assert final["usage"]["total_tokens"] == 300
    assert final["usage"]["cost_usd"] == 0.015
    assert not checkpoint_path.exists()


async def test_run_evaluation_resumes_stage1_live_output_without_rerunning_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, _ = _write_fixture_inputs(tmp_path, count=2)
    pipeline_calls: list[str] = []

    class FakeLivePipeline:
        def __init__(self, **_: Any) -> None:
            pass

        def initialize(self) -> None:
            pass

        async def run_one(self, sample: DatasetSample) -> SampleResult:
            pipeline_calls.append(sample.id)
            return SampleResult(
                sample=sample,
                response=f"Live answer for {sample.id}",
                retrieved_contexts=[f"ctx for {sample.id}"],
            )

    async def fail_402_on_q2_judge(*, dataset: Any, llm: Any, **_: Any) -> _FakeOutcome:
        if dataset.samples[0].user_input == "Pertanyaan 2?":
            llm.client.credits_exhausted = "HTTP 402: Insufficient credits"
            return _FakeOutcome(
                dataset=dataset,
                scores=[{"faithfulness": float("nan")}],
            )
        return _FakeOutcome(dataset=dataset, scores=[{"faithfulness": 1.0}])

    monkeypatch.setattr("src.eval.evaluate._index_info", lambda *_, **__: ("col", 10, None))
    monkeypatch.setattr("src.eval.evaluate.LivePipeline", FakeLivePipeline)
    monkeypatch.setattr("ragas.aevaluate", fail_402_on_q2_judge)

    partial = await run_evaluation(
        EvaluationConfig(
            dataset_path=dataset_path,
            mode="live",
            output_dir=tmp_path / "reports",
            run_name="live_stage1_resume",
            openrouter=OpenRouterSettings(api_key="test-key"),
        )
    )
    assert pipeline_calls == ["q_001", "q_002"]
    assert partial["run"]["status"] == "insufficient_credits"
    checkpoint_path = Path(partial["artifacts"]["checkpoint"])

    async def succeed_judge(*, dataset: Any, **_: Any) -> _FakeOutcome:
        assert dataset.samples[0].response == "Live answer for q_002"
        return _FakeOutcome(dataset=dataset, scores=[{"faithfulness": 0.5}])

    monkeypatch.setattr("ragas.aevaluate", succeed_judge)

    resumed = await run_evaluation(
        EvaluationConfig(
            dataset_path=dataset_path,
            mode="live",
            output_dir=tmp_path / "reports",
            resume_from=checkpoint_path,
            openrouter=OpenRouterSettings(api_key="test-key"),
        )
    )

    assert pipeline_calls == ["q_001", "q_002"]
    assert resumed["run"]["status"] == "completed"
    assert resumed["aggregate"]["metrics"]["faithfulness"] == {"mean": 0.75, "scored": 2}


async def test_run_evaluation_rejects_checkpoint_for_mismatched_dataset(
    tmp_path: Path,
) -> None:
    dataset_path, fixture_path = _write_fixture_inputs(tmp_path, count=2)
    checkpoint_path = tmp_path / "other.checkpoint.jsonl"
    checkpoint_path.write_text(
        json.dumps(
            {
                "id": "q_001",
                "user_input": "Pertanyaan berbeda?",
                "response": "x",
                "retrieved_contexts": [],
                "retrieved_chunks": [],
                "scores": {"faithfulness": 1.0},
                "failures": {},
                "scored": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match"):
        await run_evaluation(
            EvaluationConfig(
                dataset_path=dataset_path,
                mode="fixture",
                fixture_path=fixture_path,
                output_dir=tmp_path / "reports",
                resume_from=checkpoint_path,
                openrouter=OpenRouterSettings(api_key="test-key"),
            )
        )


def test_checkpoint_loader_ignores_truncated_trailing_line(tmp_path: Path) -> None:
    path = tmp_path / "cut.checkpoint.jsonl"
    valid_line = json.dumps(
        {
            "id": "q_001",
            "user_input": "Pertanyaan 1?",
            "response": "ok",
            "retrieved_contexts": ["ctx"],
            "retrieved_chunks": [],
            "scores": {"faithfulness": 0.9},
            "failures": {},
            "scored": True,
        }
    )
    path.write_text(valid_line + '\n{"id": "q_002", "broken', encoding="utf-8")

    records, _usage = load_checkpoint(path)
    assert list(records) == ["q_001"]
    assert records["q_001"]["scores"] == {"faithfulness": 0.9}


async def test_run_evaluation_resumes_from_json_report_retrying_pipeline_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, _ = _write_fixture_inputs(tmp_path, count=2)
    report_path = tmp_path / "reports" / "partial_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "usage": {"chat_requests": 4, "total_tokens": 200, "cost_usd": 0.01},
                "samples": [
                    {
                        "id": "q_001",
                        "user_input": "Pertanyaan 1?",
                        "response": "Jawaban 1",
                        "retrieved_contexts": ["ctx 1"],
                        "retrieved_chunks": [],
                        "scores": {"faithfulness": 1.0},
                        "failures": {},
                    },
                    {
                        "id": "q_002",
                        "user_input": "Pertanyaan 2?",
                        "response": "",
                        "retrieved_contexts": [],
                        "retrieved_chunks": [],
                        "scores": {},
                        "failures": {"pipeline": "403 Key limit exceeded"},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    retried: list[str] = []

    class FakeLivePipeline:
        def __init__(self, **_: Any) -> None:
            pass

        def initialize(self) -> None:
            pass

        async def run_one(self, sample: DatasetSample) -> SampleResult:
            retried.append(sample.id)
            return SampleResult(sample=sample, response="Jawaban 2", retrieved_contexts=["ctx 2"])

    async def fake_aevaluate(*, dataset: Any, **_: Any) -> _FakeOutcome:
        return _FakeOutcome(dataset=dataset, scores=[{"faithfulness": 0.5}])

    monkeypatch.setattr("src.eval.evaluate._index_info", lambda *_, **__: ("col", 10, None))
    monkeypatch.setattr("src.eval.evaluate.LivePipeline", FakeLivePipeline)
    monkeypatch.setattr("ragas.aevaluate", fake_aevaluate)

    report = await run_evaluation(
        EvaluationConfig(
            dataset_path=dataset_path,
            mode="live",
            output_dir=tmp_path / "reports",
            resume_from=report_path,
            openrouter=OpenRouterSettings(api_key="test-key"),
        )
    )

    assert retried == ["q_002"]
    assert report["run"]["name"] == "partial_report"
    assert report["run"]["status"] == "completed"
    assert report["aggregate"]["metrics"]["faithfulness"] == {"mean": 0.75, "scored": 2}


async def test_run_evaluation_resumes_from_json_report_retrying_only_failed_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, _ = _write_fixture_inputs(tmp_path, count=2)
    report_path = tmp_path / "reports" / "partial_metric.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "usage": {"chat_requests": 4, "total_tokens": 200, "cost_usd": 0.01},
                "samples": [
                    {
                        "id": "q_001",
                        "user_input": "Pertanyaan 1?",
                        "response": "Jawaban 1",
                        "retrieved_contexts": ["ctx 1"],
                        "retrieved_chunks": [],
                        "scores": {
                            "faithfulness": 1.0,
                            "context_recall": 1.0,
                            "factual_correctness(mode=f1)": 0.8,
                        },
                        "failures": {},
                    },
                    {
                        "id": "q_002",
                        "user_input": "Pertanyaan 2?",
                        "response": "Jawaban 2",
                        "retrieved_contexts": ["ctx 2"],
                        "retrieved_chunks": [],
                        "scores": {
                            "faithfulness": 1.0,
                            "context_recall": 1.0,
                        },
                        "failures": {
                            "factual_correctness(mode=f1)": "RAGAS returned no score",
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    scored_calls: list[tuple[str, list[str]]] = []

    class FailIfPipelineCalled:
        def __init__(self, **_: Any) -> None:
            raise AssertionError("LivePipeline should not initialize when resuming saved responses")

    async def fake_aevaluate(*, dataset: Any, metrics: Any, **_: Any) -> _FakeOutcome:
        names = [
            f"{m.name}(mode={m.mode})" if getattr(m, "mode", None) else m.name for m in metrics
        ]
        scored_calls.append((dataset.samples[0].user_input, names))
        return _FakeOutcome(dataset=dataset, scores=[dict.fromkeys(names, 0.6)])

    monkeypatch.setattr("src.eval.evaluate._index_info", lambda *_, **__: ("col", 10, None))
    monkeypatch.setattr("src.eval.evaluate.LivePipeline", FailIfPipelineCalled)
    monkeypatch.setattr("ragas.aevaluate", fake_aevaluate)

    report = await run_evaluation(
        EvaluationConfig(
            dataset_path=dataset_path,
            mode="live",
            output_dir=tmp_path / "reports",
            resume_from=report_path,
            openrouter=OpenRouterSettings(api_key="test-key"),
        )
    )

    assert scored_calls == [("Pertanyaan 2?", ["factual_correctness(mode=f1)"])]
    assert report["samples"][1]["scores"] == {
        "faithfulness": 1.0,
        "context_recall": 1.0,
        "factual_correctness(mode=f1)": 0.6,
    }
    assert report["samples"][1]["failures"] == {}
    assert report["aggregate"]["metrics"]["factual_correctness(mode=f1)"] == {
        "mean": 0.7,
        "scored": 2,
    }


def test_cli_parses_resume_flag_and_two_stage_interrupt_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = parse_args(
        ["evaluate", "--dataset", "d.jsonl", "--resume", "reports/run.checkpoint.jsonl"]
    )
    assert args.resume == Path("reports/run.checkpoint.jsonl")

    exited: list[int] = []
    monkeypatch.setattr("src.eval.cli.os._exit", exited.append)

    stop_event = threading.Event()
    with _install_interrupt_handler(stop_event) as handler:
        assert not stop_event.is_set()
        handler(signal.SIGINT, None)
        assert stop_event.is_set()
        assert exited == []
        handler(signal.SIGINT, None)
        assert exited == [130]


async def test_run_evaluation_runs_samples_concurrently_and_preserves_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, fixture_path = _write_fixture_inputs(tmp_path, count=4)
    delays = {
        "Pertanyaan 1?": 0.06,
        "Pertanyaan 2?": 0.01,
        "Pertanyaan 3?": 0.04,
        "Pertanyaan 4?": 0.01,
    }
    active = 0
    max_active = 0
    metric_list_ids: set[int] = set()

    async def slow_aevaluate(*, dataset: Any, metrics: list[Any], **_: Any) -> _FakeOutcome:
        nonlocal active, max_active
        question = dataset.samples[0].user_input
        metric_list_ids.add(id(metrics))
        active += 1
        max_active = max(max_active, active)
        try:
            await asyncio.sleep(delays[question])
        finally:
            active -= 1
        score = float(question.split()[1].rstrip("?")) / 10.0
        return _FakeOutcome(dataset=dataset, scores=[{"faithfulness": score}])

    monkeypatch.setattr("ragas.aevaluate", slow_aevaluate)

    report = await run_evaluation(
        EvaluationConfig(
            dataset_path=dataset_path,
            mode="fixture",
            fixture_path=fixture_path,
            output_dir=tmp_path / "reports",
            run_name="concurrent_run",
            concurrency=2,
            openrouter=OpenRouterSettings(api_key="test-key"),
        )
    )

    assert max_active == 2
    assert len(metric_list_ids) == 4
    assert [sample["id"] for sample in report["samples"]] == ["q_001", "q_002", "q_003", "q_004"]
    assert [sample["scores"]["faithfulness"] for sample in report["samples"]] == [
        0.1,
        0.2,
        0.3,
        0.4,
    ]
    assert report["run"]["status"] == "completed"


async def test_run_evaluation_rejects_non_positive_concurrency(tmp_path: Path) -> None:
    dataset_path, fixture_path = _write_fixture_inputs(tmp_path, count=1)

    with pytest.raises(ValueError, match="concurrency"):
        await run_evaluation(
            EvaluationConfig(
                dataset_path=dataset_path,
                mode="fixture",
                fixture_path=fixture_path,
                output_dir=tmp_path / "reports",
                concurrency=0,
                openrouter=OpenRouterSettings(api_key="test-key"),
            )
        )


def test_cli_parses_and_forwards_concurrency_for_evaluate_and_sweep() -> None:
    eval_args = parse_args(["evaluate", "--dataset", "d.jsonl", "--concurrency", "6"])
    assert eval_args.concurrency == 6

    sweep_args = parse_args(["sweep", "--dataset", "d.jsonl", "--concurrency", "3"])
    assert sweep_args.concurrency == 3
    assert _passthrough_args(sweep_args) == ["--concurrency", "3"]


async def test_run_evaluation_passage_recall_only_skips_ragas_and_openrouter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "ocr_cache" / "doc-1"
    cache_dir.mkdir(parents=True)
    (cache_dir / "pages.json").write_text(
        json.dumps({"pages": [{"page": 1, "extracted_text": "Minimal lulus 144 SKS."}]}),
        encoding="utf-8",
    )
    samples = [
        DatasetSample(
            id="q_001",
            user_input="Syarat lulus?",
            reference="Minimal lulus 144 SKS.",
            reference_contexts=("Minimal lulus 144 SKS.",),
            metadata={"answerable": True, "source_doc_ids": ["doc-1"]},
        )
    ]
    dataset_path = tmp_path / "testset.jsonl"
    write_dataset(dataset_path, samples)
    fixture_path = tmp_path / "responses.json"
    fixture_path.write_text(
        json.dumps(
            {
                "q_001": {
                    "response": "",
                    "retrieved_contexts": ["Minimal lulus 144 SKS."],
                }
            }
        ),
        encoding="utf-8",
    )

    async def fail_ragas(**_: Any) -> Any:
        raise AssertionError("aevaluate should not be called when only passage_recall is requested")

    monkeypatch.setattr("ragas.aevaluate", fail_ragas)

    report = await run_evaluation(
        EvaluationConfig(
            dataset_path=dataset_path,
            mode="fixture",
            fixture_path=fixture_path,
            output_dir=tmp_path / "reports",
            run_name="passage_only",
            metrics=("passage_recall",),
            ocr_cache_dir=tmp_path / "ocr_cache",
            openrouter=None,
        )
    )

    assert report["run"]["models"]["judge"] == "none (deterministic)"
    assert report["aggregate"]["metrics"] == {"passage_recall": {"mean": 1.0, "scored": 1}}
    assert report["samples"][0]["scores"] == {"passage_recall": 1.0}


def test_cli_parses_metrics_and_ocr_cache_for_evaluate_and_sweep() -> None:
    eval_args = parse_args(
        [
            "evaluate",
            "--dataset",
            "d.jsonl",
            "--metrics",
            "passage_recall",
            "faithfulness",
            "--ocr-cache",
            "custom/cache",
        ]
    )
    assert eval_args.metrics == ["passage_recall", "faithfulness"]
    assert eval_args.ocr_cache == Path("custom/cache")

    sweep_args = parse_args(
        [
            "sweep",
            "--dataset",
            "d.jsonl",
            "--metrics",
            "passage_recall",
            "--ocr-cache",
            "custom/cache",
        ]
    )
    assert _passthrough_args(sweep_args) == [
        "--metrics",
        "passage_recall",
        "--ocr-cache",
        str(Path("custom/cache")),
        "--concurrency",
        "4",
    ]


def test_build_metrics_configures_retries_and_high_coverage_decomposition() -> None:
    by_name = {metric.name: metric for metric in build_metrics()}

    assert by_name["faithfulness"].max_retries == 3
    assert by_name["context_recall"].max_retries == 3
    assert by_name["factual_correctness"].mode == "f1"
    assert by_name["factual_correctness"].atomicity == "low"
    assert by_name["factual_correctness"].coverage == "high"


async def test_run_evaluation_skips_context_recall_for_unanswerable_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    samples = [
        DatasetSample(
            id="q_001",
            user_input="Syarat lulus?",
            reference="Minimal 144 SKS.",
            reference_contexts=("Minimal 144 SKS.",),
            metadata={"answerable": True},
        ),
        DatasetSample(
            id="q_002",
            user_input="Biaya parkir pesawat?",
            reference="Informasi tidak tercantum dalam dokumen yang tersedia.",
            reference_contexts=(),
            metadata={"answerable": False},
        ),
    ]
    dataset_path = tmp_path / "testset.jsonl"
    write_dataset(dataset_path, samples)
    fixture_path = tmp_path / "testset.responses.json"
    fixture_path.write_text(
        json.dumps(
            {
                "q_001": {
                    "response": "Minimal 144 SKS.",
                    "retrieved_contexts": ["Minimal 144 SKS."],
                },
                "q_002": {"response": "Tidak tercantum di dokumen.", "retrieved_contexts": ["ctx"]},
            }
        ),
        encoding="utf-8",
    )

    seen_metrics: dict[str, list[str]] = {}

    async def fake_aevaluate(*, dataset: Any, metrics: Any, **_: Any) -> _FakeOutcome:
        question = dataset.samples[0].user_input
        names = [
            f"{m.name}(mode={m.mode})" if getattr(m, "mode", None) else m.name for m in metrics
        ]
        seen_metrics[question] = names
        return _FakeOutcome(dataset=dataset, scores=[dict.fromkeys(names, 1.0)])

    monkeypatch.setattr("ragas.aevaluate", fake_aevaluate)

    report = await run_evaluation(
        EvaluationConfig(
            dataset_path=dataset_path,
            mode="fixture",
            fixture_path=fixture_path,
            output_dir=tmp_path / "reports",
            run_name="unanswerable_skip_cr",
            openrouter=OpenRouterSettings(api_key="test-key"),
        )
    )

    assert "context_recall" in seen_metrics["Syarat lulus?"]
    assert "context_recall" not in seen_metrics["Biaya parkir pesawat?"]
    assert report["aggregate"]["metrics"]["context_recall"] == {"mean": 1.0, "scored": 1}
    assert report["aggregate"]["metrics"]["factual_correctness(mode=f1)"] == {
        "mean": 1.0,
        "scored": 2,
    }
    assert report["samples"][1]["failures"] == {}


async def test_run_evaluation_marks_empty_response_unscored_without_calling_ragas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    samples = [DatasetSample(id="q_001", user_input="Pertanyaan?", reference="Jawaban.")]
    dataset_path = tmp_path / "testset.jsonl"
    write_dataset(dataset_path, samples)
    fixture_path = tmp_path / "testset.responses.json"
    fixture_path.write_text(
        json.dumps({"q_001": {"response": "   [1]  ", "retrieved_contexts": ["ctx"]}}),
        encoding="utf-8",
    )

    async def fail_if_called(**_: Any) -> Any:
        raise AssertionError("aevaluate should not run on an empty response")

    monkeypatch.setattr("ragas.aevaluate", fail_if_called)

    report = await run_evaluation(
        EvaluationConfig(
            dataset_path=dataset_path,
            mode="fixture",
            fixture_path=fixture_path,
            output_dir=tmp_path / "reports",
            run_name="empty_response",
            openrouter=OpenRouterSettings(api_key="test-key"),
        )
    )

    assert report["samples"][0]["scores"] == {}
    assert report["samples"][0]["failures"] == {
        "faithfulness": "Empty response",
        "context_recall": "Empty response",
        "factual_correctness(mode=f1)": "Empty response",
    }
    assert report["aggregate"]["metrics"]["factual_correctness(mode=f1)"] == {
        "mean": None,
        "scored": 0,
    }


async def test_run_evaluation_uses_dataset_and_strategy_subfolder_for_default_output_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.config import get_settings

    work_dir = tmp_path.resolve()
    dataset_path, fixture_path = _write_fixture_inputs(work_dir, count=1)

    async def fake_aevaluate(*, dataset: Any, **_: Any) -> _FakeOutcome:
        return _FakeOutcome(
            dataset=dataset,
            scores=[
                {"faithfulness": 1.0, "context_recall": 1.0, "factual_correctness(mode=f1)": 1.0}
            ],
        )

    monkeypatch.setattr("ragas.aevaluate", fake_aevaluate)
    monkeypatch.setenv("RETRIEVAL_STRATEGY", "reranker")
    get_settings.cache_clear()

    try:
        with monkeypatch.context() as mp:
            mp.chdir(work_dir)
            report = await run_evaluation(
                EvaluationConfig(
                    dataset_path=dataset_path,
                    mode="fixture",
                    fixture_path=fixture_path,
                    run_name="default_dir_run",
                    openrouter=OpenRouterSettings(api_key="test-key"),
                )
            )

            json_path = Path(report["artifacts"]["json"])
            assert json_path.parent == DEFAULT_OUTPUT_DIR / "testset" / "reranker"
            assert json_path.is_file()
    finally:
        get_settings.cache_clear()


async def test_run_evaluation_resume_stays_in_existing_dataset_strategy_subfolder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_dir = tmp_path.resolve()
    dataset_path, fixture_path = _write_fixture_inputs(work_dir, count=2)
    run_folder = DEFAULT_OUTPUT_DIR / "testset" / "reranker"

    async def fake_aevaluate(*, dataset: Any, **_: Any) -> _FakeOutcome:
        return _FakeOutcome(dataset=dataset, scores=[{"faithfulness": 0.5}])

    monkeypatch.setattr("ragas.aevaluate", fake_aevaluate)

    with monkeypatch.context() as mp:
        mp.chdir(work_dir)
        run_folder.mkdir(parents=True, exist_ok=True)
        checkpoint_path = run_folder / "resumed_run.checkpoint.jsonl"
        checkpoint_path.write_text(
            json.dumps(
                {
                    "id": "q_001",
                    "user_input": "Pertanyaan 1?",
                    "response": "Kandidat 1 [1].",
                    "retrieved_contexts": ["ctx 1"],
                    "retrieved_chunks": [],
                    "scores": {"faithfulness": 1.0},
                    "failures": {},
                    "scored": True,
                }
            )
            + "\n",
            encoding="utf-8",
        )

        report = await run_evaluation(
            EvaluationConfig(
                dataset_path=dataset_path,
                mode="fixture",
                fixture_path=fixture_path,
                resume_from=checkpoint_path,
                openrouter=OpenRouterSettings(api_key="test-key"),
            )
        )

        json_path = Path(report["artifacts"]["json"])
        assert json_path.parent == run_folder
        assert json_path.name == "resumed_run.json"
        assert json_path.is_file()
        assert not checkpoint_path.exists()
