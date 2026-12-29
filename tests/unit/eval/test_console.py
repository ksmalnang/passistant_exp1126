"""Unit tests for evaluation console rendering, noise control, and CLI verbosity flags."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from src.config.logging import configure_logging
from src.eval import console as eval_console
from src.eval.cli import _passthrough_args, _run_validate, parse_args
from src.eval.console import (
    RunTracker,
    configure_eval_logging,
    reapply_eval_logging,
    render_comparison,
    render_evaluation_summary,
    render_multiturn_summary,
    render_validate_stats,
)
from src.eval.dataset import write_dataset
from src.eval.models import DatasetSample, SampleResult
from src.eval.multiturn.models import ConversationResult, ConversationSample, TurnResult, TurnSample
from src.eval.openrouter import Usage


def _capture_console(*, is_terminal: bool = False) -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    con = Console(
        file=buf,
        force_terminal=is_terminal,
        color_system=None if not is_terminal else "standard",
        width=120,
        highlight=False,
    )
    return con, buf


@pytest.fixture(autouse=True)
def _restore_logging_state():
    root = logging.getLogger()
    prev_handlers = list(root.handlers)
    prev_level = root.level
    tracked_names = (
        "src.eval",
        "ragas",
        "py.warnings",
        *eval_console._APP_INTERNAL_LOGGERS,
        *eval_console._THIRD_PARTY_LOGGERS,
    )
    prev_levels = {name: logging.getLogger(name).level for name in tracked_names}
    prev_console = eval_console._console
    prev_err = eval_console._err_console
    prev_verbosity = eval_console._verbosity
    prev_configured = eval_console._logging_configured
    try:
        yield
    finally:
        for h in list(root.handlers):
            root.removeHandler(h)
        for h in prev_handlers:
            root.addHandler(h)
        root.setLevel(prev_level)
        for name, level in prev_levels.items():
            logging.getLogger(name).setLevel(level)
        eval_console._console = prev_console
        eval_console._err_console = prev_err
        eval_console._verbosity = prev_verbosity
        eval_console._logging_configured = prev_configured


def test_eval_logging_suppresses_third_party_and_internal_noise_in_normal_mode() -> None:
    out_con, out_buf = _capture_console(is_terminal=False)
    err_con, err_buf = _capture_console(is_terminal=False)
    configure_eval_logging("normal", console=out_con, err_console=err_con)

    logging.getLogger("httpx").info("HTTP Request: POST https://openrouter.ai/api/v1 200 OK")
    logging.getLogger("src.utils.nodes.retrieval").info("Retrieved chunks")
    logging.getLogger("src.clients.redis").warning("Redis get failed")
    logging.getLogger("ragas.executor").error("raw ragas traceback")
    logging.getLogger("src.eval.openrouter").warning("Retry [1/6] after 429")

    logged = out_buf.getvalue() + err_buf.getvalue()
    assert "HTTP Request" not in logged
    assert "Retrieved chunks" not in logged
    assert "Redis get failed" not in logged
    assert "raw ragas traceback" not in logged
    assert "Retry [1/6] after 429" in logged


def test_eval_logging_verbose_exposes_internal_pipeline_and_quiet_keeps_errors_only() -> None:
    out_con, out_buf = _capture_console(is_terminal=False)
    err_con, err_buf = _capture_console(is_terminal=False)
    configure_eval_logging("verbose", console=out_con, err_console=err_con)

    logging.getLogger("httpx").info("HTTP 200 OK")
    logging.getLogger("src.utils.nodes.retrieval").info("Retrieved 5 chunks")

    verbose_out = out_buf.getvalue() + err_buf.getvalue()
    assert "HTTP 200 OK" not in verbose_out
    assert "Retrieved 5 chunks" in verbose_out

    q_out, q_out_buf = _capture_console(is_terminal=False)
    q_err, q_err_buf = _capture_console(is_terminal=False)
    configure_eval_logging("quiet", console=q_out, err_console=q_err)

    logging.getLogger("src.eval.openrouter").warning("Retry warning")
    logging.getLogger("src.eval.evaluate").error("Credits exhausted")

    quiet_out = q_out_buf.getvalue() + q_err_buf.getvalue()
    assert "Retry warning" not in quiet_out
    assert "Credits exhausted" in quiet_out


def test_reapply_eval_logging_recovers_after_app_configure_logging() -> None:
    out_con, out_buf = _capture_console(is_terminal=False)
    err_con, err_buf = _capture_console(is_terminal=False)
    configure_eval_logging("normal", console=out_con, err_console=err_con)

    # Simulate importing src.agent which calls src.config.logging.configure_logging().
    configure_logging()
    reapply_eval_logging()

    logging.getLogger("src.utils.nodes.retrieval").info("should stay muted")
    logging.getLogger("src.eval.openrouter").warning("visible after reapply")

    combined = out_buf.getvalue() + err_buf.getvalue()
    assert "should stay muted" not in combined
    assert "visible after reapply" in combined


def test_run_tracker_single_turn_plain_fallback_and_quiet_mode() -> None:
    con, buf = _capture_console(is_terminal=False)
    usage = Usage(chat_requests=4, total_tokens=1200, cost_usd=0.0125)
    s1 = DatasetSample(id="q_001", user_input="Q1?", reference="A1")
    s2 = DatasetSample(id="q_002", user_input="Q2?", reference="A2")
    s3 = DatasetSample(id="q_003", user_input="Q3?", reference="A3")

    with RunTracker(3, "evaluate", usage=usage, console=con, verbosity="normal") as tracker:
        tracker.record_sample(
            SampleResult(
                sample=s1,
                response="ok",
                retrieved_contexts=["c1", "c2"],
                scores={"faithfulness": 0.95, "factual_correctness(mode=f1)": 0.88},
            ),
            elapsed=2.4,
        )
        tracker.record_sample(
            SampleResult(
                sample=s2,
                response="weak",
                retrieved_contexts=["c1"],
                scores={"faithfulness": 0.42},
                failures={"context_recall": "RAGAS returned no score"},
            ),
            elapsed=3.1,
        )
        tracker.record_sample(
            SampleResult(
                sample=s3,
                response="",
                retrieved_contexts=[],
                failures={"pipeline": "Qdrant timeout"},
            ),
            elapsed=1.2,
        )

    text = buf.getvalue()
    assert "[1/3] OK" in text
    assert "q_001" in text
    assert "faith=0.95" in text
    assert "fact=0.88" in text
    assert "[2/3] WARN" in text
    assert "ctx_rec=ERR" in text
    assert "[3/3] FAIL" in text
    assert "pipeline: Qdrant timeout" in text
    assert "$0.0125" in text

    q_con, q_buf = _capture_console(is_terminal=False)
    with RunTracker(1, "evaluate", usage=usage, console=q_con, verbosity="quiet") as tracker:
        tracker.record_sample(
            SampleResult(
                sample=s1, response="ok", retrieved_contexts=["c1"], scores={"faithfulness": 1.0}
            ),
            elapsed=1.0,
        )
    assert q_buf.getvalue() == ""


def test_run_tracker_multiturn_renders_grouped_turn_sublines() -> None:
    con, buf = _capture_console(is_terminal=False)
    t1 = TurnSample(user_input="Halo", metadata={"turn_type": "greeting"})
    t2 = TurnSample(
        user_input="Syarat cuti?",
        reference="Minimal 1 tahun.",
        metadata={"turn_type": "initial", "answerable": True},
    )
    conv = ConversationSample(id="mt_001", turns=(t1, t2), reference="Memahami syarat cuti.")
    result = ConversationResult(
        conversation=conv,
        turns=[
            TurnResult(
                turn_index=1,
                turn=t1,
                response="Halo!",
                retrieved_contexts=[],
                intent="general_chat",
                skipped={"faithfulness": "Non-evaluative turn"},
            ),
            TurnResult(
                turn_index=2,
                turn=t2,
                response="Minimal 1 tahun.",
                retrieved_contexts=["ctx1", "ctx2"],
                intent="query_document",
                scores={"faithfulness": 0.96, "passage_recall": 1.0},
            ),
        ],
        scores={"agent_goal_accuracy": 1.0},
    )

    with RunTracker(1, "evaluate-multiturn", console=con, verbosity="normal") as tracker:
        tracker.record_conversation(result, elapsed=9.5)

    text = buf.getvalue()
    assert "[1/1] OK" in text
    assert "mt_001" in text
    assert "goal=1.00" in text
    assert "macro:" in text
    assert "t1 greeting" in text
    assert "intent=general_chat" in text
    assert "skipped (Non-evaluative turn)" in text
    assert "t2 initial" in text
    assert "ctx=2" in text
    assert "faith=0.96" in text
    assert "pr=1.00" in text


def test_render_evaluation_summary_includes_diagnostics_and_resume_command() -> None:
    con, buf = _capture_console(is_terminal=False)
    report: dict[str, Any] = {
        "run": {
            "name": "20261228_sample",
            "status": "interrupted",
            "stop_reason": "Interrupted by user",
            "duration_seconds": 14.2,
            "mode": "fixture",
            "dataset": {
                "name": "testset.jsonl",
                "path": "testset.jsonl",
                "sample_count": 3,
                "total_samples": 5,
            },
            "retrieval": {"strategy": "reranker", "top_k": 8},
            "models": {"judge": "judge-m", "embedding": "emb-m", "pipeline": "none"},
        },
        "aggregate": {
            "sample_count": 3,
            "metrics": {
                "faithfulness": {"mean": 0.65, "scored": 2},
                "passage_recall": {"mean": 0.50, "scored": 2},
            },
        },
        "usage": {
            "request_count": 6,
            "chat_requests": 6,
            "embedding_requests": 0,
            "prompt_tokens": 500,
            "completion_tokens": 200,
            "total_tokens": 700,
            "cost_usd": 0.0042,
        },
        "samples": [
            {
                "id": "q_001",
                "user_input": "Perfect question?",
                "scores": {"faithfulness": 1.0, "passage_recall": 1.0},
                "failures": {},
            },
            {
                "id": "q_002",
                "user_input": "Hard question [1] with brackets?",
                "scores": {"faithfulness": 0.30, "passage_recall": 0.0},
                "failures": {},
            },
            {
                "id": "q_003",
                "user_input": "Broken question?",
                "scores": {},
                "failures": {
                    "pipeline": "timeout",
                    "faithfulness": "Skipped due to pipeline failure",
                },
            },
        ],
        "artifacts": {
            "json": "reports/20261228_sample.json",
            "checkpoint": "reports/20261228_sample.checkpoint.jsonl",
        },
    }

    render_evaluation_summary(report, fixture_path=Path("resp.json"), console=con)
    text = buf.getvalue()
    assert "Summary · 20261228_sample [INTERRUPTED]" in text
    assert "Interrupted by user" in text
    assert "0.6500" in text
    assert "Failures (2)" in text
    assert "q_003" in text
    assert "Lowest-Scoring Samples (top 1)" in text
    assert "q_002" in text
    assert "Perfect question?" not in text
    assert "Hard question [1] with brackets?" in text
    assert "--fixture resp.json --resume reports/20261228_sample.checkpoint.jsonl" in text


def test_render_multiturn_summary_and_comparison() -> None:
    con, buf = _capture_console(is_terminal=False)
    mt_report: dict[str, Any] = {
        "run": {
            "name": "mt_run",
            "status": "completed",
            "duration_seconds": 25.0,
            "mode": "live",
            "dataset": {
                "name": "mt.jsonl",
                "path": "mt.jsonl",
                "conversation_count": 1,
                "total_conversations": 1,
                "turn_count": 2,
            },
            "retrieval": {"strategy": "rrf", "top_k": 5},
            "models": {"judge": "judge-m", "embedding": "emb-m", "pipeline": "pipe-m"},
        },
        "aggregate": {
            "conversation_metrics": {
                "agent_goal_accuracy": {"mean": 0.8, "scored": 1, "skipped": 0, "failed": 0}
            },
            "turn_metrics_macro": {
                "faithfulness": {"mean": 0.45, "scored": 1, "skipped": 0, "failed": 0}
            },
            "turn_metrics_micro": {
                "faithfulness": {"mean": 0.45, "scored": 1, "skipped": 1, "failed": 0}
            },
            "metrics": {},
        },
        "usage": {
            "request_count": 3,
            "chat_requests": 3,
            "embedding_requests": 0,
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "cost_usd": 0.001,
        },
        "conversations": [
            {
                "id": "mt_001",
                "metadata": {"category": "follow_up"},
                "scores": {"agent_goal_accuracy": 0.8},
                "failures": {},
                "turns": [
                    {
                        "turn_index": 1,
                        "user_input": "Halo",
                        "metadata": {"turn_type": "greeting"},
                        "scores": {},
                        "failures": {},
                    },
                    {
                        "turn_index": 2,
                        "user_input": "Kapan jadwal sidang?",
                        "metadata": {"turn_type": "initial"},
                        "scores": {"faithfulness": 0.45},
                        "failures": {"context_recall": "parse error"},
                    },
                ],
            }
        ],
        "artifacts": {"json": "reports/mt_run.json"},
    }
    render_multiturn_summary(mt_report, console=con)
    mt_text = buf.getvalue()
    assert "Conversation-Level Metrics" in mt_text
    assert "Per-Turn RAG Metrics (Macro vs Micro)" in mt_text
    assert "mt_001#t2" in mt_text
    assert "parse error" in mt_text
    assert "Lowest-Scoring Turns (top 1)" in mt_text

    cmp_con, cmp_buf = _capture_console(is_terminal=False)
    comparison = {
        "datasets": [
            {
                "dataset": "testset.jsonl",
                "sample_count": 10,
                "metrics": ["faithfulness"],
                "strategies": {
                    "similarity": {"metrics": {"faithfulness": {"mean": 0.70, "scored": 10}}},
                    "reranker": {"metrics": {"faithfulness": {"mean": 0.85, "scored": 10}}},
                },
                "best": {"faithfulness": "reranker"},
                "warnings": ["strategies differ on top_k: reranker=8, similarity=5"],
                "delta_vs_baseline": {
                    "baseline": "similarity",
                    "strategies": {"reranker": {"faithfulness": 0.15}},
                },
            }
        ]
    }
    render_comparison(comparison, {"json": Path("cmp.json")}, console=cmp_con)
    cmp_text = cmp_buf.getvalue()
    assert "Retrieval Strategy Comparison" in cmp_text
    assert "0.8500" in cmp_text
    assert "reranker" in cmp_text
    assert "Warning: strategies differ on top_k" in cmp_text
    assert "+0.1500" in cmp_text


def test_cli_verbosity_flags_and_validate_json_toggle(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Verbosity accepted both before and after subcommand.
    a1 = parse_args(["-v", "evaluate", "--dataset", "d.jsonl"])
    a2 = parse_args(["evaluate", "--dataset", "d.jsonl", "--quiet"])
    assert a1.root_verbose is True
    assert a2.quiet is True

    sw_v = parse_args(["sweep", "--dataset", "d.jsonl", "-v"])
    sw_q = parse_args(["-q", "sweep", "--dataset", "d.jsonl"])
    assert "--verbose" in _passthrough_args(sw_v)
    assert "--quiet" in _passthrough_args(sw_q)

    with pytest.raises(SystemExit):
        parse_args(["-v", "evaluate", "--dataset", "d.jsonl", "-q"])

    dataset_path = tmp_path / "mini.jsonl"
    write_dataset(
        dataset_path,
        [
            DatasetSample(
                id="q_001",
                user_input="Q?",
                reference="A.",
                reference_contexts=("ctx",),
                metadata={"topic": "skripsi", "question_type": "simple", "answerable": True},
            )
        ],
    )

    json_args = parse_args(["validate", "--dataset", str(dataset_path), "--json"])
    _run_validate(json_args)
    parsed_json = json.loads(capsys.readouterr().out)
    assert parsed_json["samples"] == 1
    assert parsed_json["topic"] == {"skripsi": 1}

    rich_con, rich_buf = _capture_console(is_terminal=False)
    render_validate_stats(dataset_path, parsed_json, console=rich_con)
    rich_text = rich_buf.getvalue()
    assert "Dataset Valid" in rich_text
    assert "samples=1" in rich_text
    assert "skripsi=1" in rich_text
