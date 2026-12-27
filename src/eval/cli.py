"""Command-line interface for dataset generation, evaluation, and comparison."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.eval.compare import (
    DEFAULT_STRATEGIES,
    build_comparison,
    load_reports,
    render_comparison_markdown,
    repo_root,
    sweep_strategies,
    write_comparison,
)
from src.eval.dataset import DatasetError, dataset_stats, load_dataset
from src.eval.evaluate import resolve_metrics, run_evaluation
from src.eval.generate import build_dataset, default_responses_path
from src.eval.models import (
    ALL_METRIC_NAMES,
    DEFAULT_CONCURRENCY,
    DEFAULT_OCR_CACHE_DIR,
    DEFAULT_OUTPUT_DIR,
    OUTPUT_FORMAT_NAMES,
    RAGAS_METRIC_NAMES,
    EvaluationConfig,
    OpenRouterSettings,
    is_default_reports_dir,
    resolve_output_dir,
    resolve_output_formats,
)
from src.eval.multiturn.compare import (
    build_multiturn_comparison,
    load_multiturn_reports,
    render_multiturn_comparison_markdown,
    sweep_multiturn_strategies,
    write_multiturn_comparison,
)
from src.eval.multiturn.dataset import load_multiturn_dataset, multiturn_dataset_stats
from src.eval.multiturn.evaluate import run_multiturn_evaluation
from src.eval.multiturn.models import (
    ALL_MULTITURN_RAGAS_METRIC_NAMES,
    MULTITURN_METRIC_CHOICES,
    MultiTurnEvaluationConfig,
    resolve_multiturn_metrics,
)

logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for `python -m src.eval` and the `ragas-eval` console script."""
    _configure_logging()
    signal.signal(signal.SIGINT, _force_exit)
    signal.signal(signal.SIGTERM, _force_exit)
    args = parse_args(argv)
    args.handler(args)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="src.eval",
        description="Generate RAGAS datasets, evaluate the pipeline, and compare strategies",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    evaluate = subparsers.add_parser("evaluate", help="Score a dataset with RAGAS")
    _add_evaluate_args(evaluate)
    evaluate.set_defaults(handler=_run_evaluate)

    build = subparsers.add_parser(
        "build-dataset", help="Generate a dataset from indexed documents with RAGAS"
    )
    _add_build_args(build)
    build.set_defaults(handler=_run_build_dataset)

    validate = subparsers.add_parser("validate", help="Validate a dataset and print its stats")
    validate.add_argument("--dataset", type=Path, required=True)
    validate.set_defaults(handler=_run_validate)

    compare = subparsers.add_parser("compare", help="Compare evaluation reports")
    compare.add_argument("reports", type=Path, nargs="+")
    compare.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    compare.add_argument("--name", default=None, help="Comparison file stem")
    _add_format_args(compare)
    compare.set_defaults(handler=_run_compare)

    sweep = subparsers.add_parser(
        "sweep", help="Run live evaluation for every retrieval strategy, then compare"
    )
    _add_sweep_args(sweep)
    sweep.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES))
    sweep.add_argument("--name", default=None, help="Comparison file stem")
    sweep.set_defaults(handler=_run_sweep)

    validate_mt = subparsers.add_parser(
        "validate-multiturn", help="Validate a multi-turn dataset and print its stats"
    )
    validate_mt.add_argument("--dataset", type=Path, required=True)
    validate_mt.set_defaults(handler=_run_validate_multiturn)

    evaluate_mt = subparsers.add_parser(
        "evaluate-multiturn", help="Score a multi-turn dataset with RAGAS"
    )
    _add_evaluate_multiturn_args(evaluate_mt)
    evaluate_mt.set_defaults(handler=_run_evaluate_multiturn)

    compare_mt = subparsers.add_parser(
        "compare-multiturn", help="Compare multi-turn evaluation reports"
    )
    compare_mt.add_argument("reports", type=Path, nargs="+")
    compare_mt.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    compare_mt.add_argument("--name", default=None, help="Comparison file stem")
    _add_format_args(compare_mt)
    compare_mt.set_defaults(handler=_run_compare_multiturn)

    sweep_mt = subparsers.add_parser(
        "sweep-multiturn",
        help="Run live multi-turn evaluation for every retrieval strategy, then compare",
    )
    _add_sweep_multiturn_args(sweep_mt)
    sweep_mt.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES))
    sweep_mt.add_argument("--name", default=None, help="Comparison file stem")
    sweep_mt.set_defaults(handler=_run_sweep_multiturn)

    return parser.parse_args(argv)


def _add_shared_run_args(
    parser: argparse.ArgumentParser,
    *,
    metric_choices: Sequence[str] = (*ALL_METRIC_NAMES, "ragas", "all"),
    concurrency_help: str = f"Number of samples to evaluate concurrently (default: {DEFAULT_CONCURRENCY})",
) -> None:
    parser.add_argument("--dataset", type=Path, required=True, help="Dataset JSONL path")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=concurrency_help,
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=metric_choices,
        default=None,
        help="Metrics to run (default: RAGAS metrics + passage_recall when OCR cache exists)",
    )
    parser.add_argument(
        "--ocr-cache",
        type=Path,
        default=None,
        help=f"OCR cache directory for passage_recall (default: {DEFAULT_OCR_CACHE_DIR})",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="Optional corpus.json manifest restricting document IDs loaded for passage_recall",
    )
    _add_format_args(parser)


def _add_format_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=(*OUTPUT_FORMAT_NAMES, "all"),
        default=None,
        help="Output formats to write; json is always written (default: json)",
    )


def _add_evaluate_args(parser: argparse.ArgumentParser) -> None:
    _add_shared_run_args(parser)
    parser.add_argument(
        "--mode",
        choices=("fixture", "live"),
        default="fixture",
        help="'fixture' scores a --fixture responses file; 'live' runs the pipeline (default: fixture)",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=None,
        help="Responses JSON {id: {response, retrieved_contexts}} for fixture mode",
    )
    parser.add_argument("--run-name", default=None, help="Report file stem")
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume an interrupted evaluation from its .checkpoint.jsonl file",
    )
    parser.add_argument(
        "--strategy",
        choices=DEFAULT_STRATEGIES,
        default=None,
        help="Override RETRIEVAL_STRATEGY for this run",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Override RETRIEVAL_TOP_K")
    _add_openrouter_args(parser)


def _add_sweep_args(parser: argparse.ArgumentParser) -> None:
    _add_shared_run_args(parser)
    _add_openrouter_args(parser)


def _add_evaluate_multiturn_args(parser: argparse.ArgumentParser) -> None:
    _add_shared_run_args(
        parser,
        metric_choices=MULTITURN_METRIC_CHOICES,
        concurrency_help=(
            f"Number of conversations to evaluate concurrently (default: {DEFAULT_CONCURRENCY})"
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("fixture", "live"),
        default="fixture",
        help="'fixture' scores a --fixture file (JSON/report/turns.jsonl); 'live' runs full LangGraph",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=None,
        help="Multi-turn responses JSON, prior multi-turn report .json, or turns.jsonl",
    )
    parser.add_argument("--run-name", default=None, help="Report file stem")
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume an interrupted multi-turn evaluation from .checkpoint.jsonl or .json report",
    )
    parser.add_argument(
        "--strategy",
        choices=DEFAULT_STRATEGIES,
        default=None,
        help="Override RETRIEVAL_STRATEGY for this run",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Override RETRIEVAL_TOP_K")
    _add_openrouter_args(parser)


def _add_sweep_multiturn_args(parser: argparse.ArgumentParser) -> None:
    _add_shared_run_args(
        parser,
        metric_choices=MULTITURN_METRIC_CHOICES,
        concurrency_help=(
            f"Number of conversations to evaluate concurrently (default: {DEFAULT_CONCURRENCY})"
        ),
    )
    _add_openrouter_args(parser)


def _add_build_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", type=Path, required=True, help="Dataset JSONL path to write")
    parser.add_argument("--testset-size", type=int, default=20, help="Number of Q&A pairs")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Chunks to sample; default scales with --testset-size (4x, 12-200)",
    )
    parser.add_argument(
        "--per-document-limit", type=int, default=30, help="Max chunks per source document"
    )
    parser.add_argument("--collection", default=None, help="Qdrant collection override")
    parser.add_argument(
        "--no-pipeline",
        action="store_true",
        help="Skip capturing pipeline responses to the sidecar file",
    )
    parser.add_argument(
        "--responses",
        type=Path,
        default=None,
        help="Sidecar path for captured responses (default: <output>.responses.json)",
    )
    parser.add_argument(
        "--dataset-version", default="v1", help="Value written to metadata.dataset_version"
    )
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed")
    _add_openrouter_args(parser)


def _add_openrouter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--min-interval", type=float, default=None, dest="min_interval")
    parser.add_argument("--jitter", type=float, default=None)
    parser.add_argument("--max-retries", type=int, default=None)
    parser.add_argument("--backoff", type=float, default=None)


def _run_evaluate(args: argparse.Namespace) -> None:
    if args.mode == "live" and args.fixture:
        raise SystemExit("--fixture only applies to --mode fixture")
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be at least 1")
    _apply_env_overrides(args)
    ocr_cache = args.ocr_cache if args.ocr_cache is not None else DEFAULT_OCR_CACHE_DIR
    has_ocr_cache = ocr_cache.is_dir()
    if args.metrics is None:
        resolved_metrics = resolve_metrics(None, include_passage_recall=has_ocr_cache)
    else:
        resolved_metrics = resolve_metrics(args.metrics, include_passage_recall=True)
    needs_openrouter = args.mode == "live" or any(
        name in RAGAS_METRIC_NAMES for name in resolved_metrics
    )
    openrouter = _openrouter_settings(args) if needs_openrouter else None

    output_dir = args.output_dir
    if args.resume is not None and is_default_reports_dir(output_dir):
        output_dir = args.resume.parent
    config = EvaluationConfig(
        dataset_path=args.dataset,
        mode=args.mode,
        fixture_path=args.fixture,
        output_dir=output_dir,
        run_name=args.run_name,
        openrouter=openrouter,
        resume_from=args.resume,
        concurrency=args.concurrency,
        metrics=resolved_metrics,
        ocr_cache_dir=ocr_cache if "passage_recall" in resolved_metrics else None,
        corpus_path=args.corpus,
        output_formats=resolve_output_formats(args.formats),
    )
    stop_event = threading.Event()
    with _install_interrupt_handler(stop_event):
        report = asyncio.run(run_evaluation(config, stop_event=stop_event))
    _print_report_summary(report, args)
    status = report["run"].get("status", "completed")
    if status == "interrupted":
        raise SystemExit(130)
    if status == "insufficient_credits":
        raise SystemExit(2)


def _run_build_dataset(args: argparse.Namespace) -> None:
    samples = build_dataset(
        output_path=args.output,
        testset_size=args.testset_size,
        sample_size=args.sample_size,
        per_document_limit=args.per_document_limit,
        collection=args.collection,
        capture_pipeline=not args.no_pipeline,
        responses_path=args.responses,
        dataset_version=args.dataset_version,
        seed=args.seed,
        openrouter=_openrouter_settings(args),
    )
    print(f"Wrote {len(samples)} samples to {args.output}")
    if not args.no_pipeline:
        print(f"Pipeline responses: {args.responses or default_responses_path(args.output)}")


def _run_validate(args: argparse.Namespace) -> None:
    try:
        samples = load_dataset(args.dataset)
    except DatasetError as exc:
        for error in exc.errors:
            print(error, file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(dataset_stats(samples), indent=2))


def _run_compare(args: argparse.Namespace) -> None:
    comparison = build_comparison(load_reports(args.reports))
    paths = write_comparison(
        comparison,
        args.output_dir,
        args.name,
        formats=resolve_output_formats(args.formats),
    )
    print(render_comparison_markdown(comparison))
    print("Comparison artifacts:")
    for kind, path in paths.items():
        print(f"  {kind:9s} {path}")


def _run_sweep(args: argparse.Namespace) -> None:
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be at least 1")
    output_dir = resolve_output_dir(args.output_dir, dataset_name=args.dataset.stem)
    output_dir = output_dir if output_dir.is_absolute() else repo_root() / output_dir
    report_paths = sweep_strategies(
        dataset=args.dataset,
        strategies=args.strategies,
        output_dir=output_dir,
        extra_args=_passthrough_args(args),
    )
    comparison = build_comparison(load_reports(report_paths))
    paths = write_comparison(
        comparison,
        output_dir,
        args.name,
        formats=resolve_output_formats(args.formats),
    )
    print(render_comparison_markdown(comparison))
    print("Comparison artifacts:")
    for kind, path in paths.items():
        print(f"  {kind:9s} {path}")


def _run_validate_multiturn(args: argparse.Namespace) -> None:
    try:
        conversations = load_multiturn_dataset(args.dataset)
    except DatasetError as exc:
        for error in exc.errors:
            print(error, file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(multiturn_dataset_stats(conversations), indent=2))


def _run_evaluate_multiturn(args: argparse.Namespace) -> None:
    if args.mode == "live" and args.fixture:
        raise SystemExit("--fixture only applies to --mode fixture")
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be at least 1")
    _apply_env_overrides(args)
    ocr_cache = args.ocr_cache if args.ocr_cache is not None else DEFAULT_OCR_CACHE_DIR
    has_ocr_cache = ocr_cache.is_dir()
    if args.metrics is None:
        resolved_metrics = resolve_multiturn_metrics(None, include_passage_recall=has_ocr_cache)
    else:
        resolved_metrics = resolve_multiturn_metrics(args.metrics, include_passage_recall=True)
    needs_openrouter = args.mode == "live" or any(
        name in ALL_MULTITURN_RAGAS_METRIC_NAMES for name in resolved_metrics
    )
    openrouter = _openrouter_settings(args) if needs_openrouter else None

    output_dir = args.output_dir
    if args.resume is not None and is_default_reports_dir(output_dir):
        output_dir = args.resume.parent
    config = MultiTurnEvaluationConfig(
        dataset_path=args.dataset,
        mode=args.mode,
        fixture_path=args.fixture,
        output_dir=output_dir,
        run_name=args.run_name,
        openrouter=openrouter,
        resume_from=args.resume,
        concurrency=args.concurrency,
        metrics=resolved_metrics,
        ocr_cache_dir=ocr_cache if "passage_recall" in resolved_metrics else None,
        corpus_path=args.corpus,
        output_formats=resolve_output_formats(args.formats),
    )
    stop_event = threading.Event()
    with _install_interrupt_handler(stop_event):
        report = asyncio.run(run_multiturn_evaluation(config, stop_event=stop_event))
    _print_multiturn_report_summary(report, args)
    status = report["run"].get("status", "completed")
    if status == "interrupted":
        raise SystemExit(130)
    if status == "insufficient_credits":
        raise SystemExit(2)


def _run_compare_multiturn(args: argparse.Namespace) -> None:
    comparison = build_multiturn_comparison(load_multiturn_reports(args.reports))
    paths = write_multiturn_comparison(
        comparison,
        args.output_dir,
        args.name,
        formats=resolve_output_formats(args.formats),
    )
    print(render_multiturn_comparison_markdown(comparison))
    print("Comparison artifacts:")
    for kind, path in paths.items():
        print(f"  {kind:9s} {path}")


def _run_sweep_multiturn(args: argparse.Namespace) -> None:
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be at least 1")
    output_dir = resolve_output_dir(args.output_dir, dataset_name=args.dataset.stem)
    output_dir = output_dir if output_dir.is_absolute() else repo_root() / output_dir
    report_paths = sweep_multiturn_strategies(
        dataset=args.dataset,
        strategies=args.strategies,
        output_dir=output_dir,
        extra_args=_passthrough_args(args),
    )
    comparison = build_multiturn_comparison(load_multiturn_reports(report_paths))
    paths = write_multiturn_comparison(
        comparison,
        output_dir,
        args.name,
        formats=resolve_output_formats(args.formats),
    )
    print(render_multiturn_comparison_markdown(comparison))
    print("Comparison artifacts:")
    for kind, path in paths.items():
        print(f"  {kind:9s} {path}")


def _apply_env_overrides(args: argparse.Namespace) -> None:
    """Apply retrieval overrides before any settings object is created."""
    strategy = getattr(args, "strategy", None)
    if strategy:
        os.environ["RETRIEVAL_STRATEGY"] = strategy
    top_k = getattr(args, "top_k", None)
    if top_k:
        os.environ["RETRIEVAL_TOP_K"] = str(top_k)


def _openrouter_settings(args: argparse.Namespace) -> OpenRouterSettings:
    from src.config import get_settings

    settings = get_settings()
    api_key = settings.OPENROUTER_API_KEY or settings.OPENAI_API_KEY
    if not api_key:
        raise SystemExit("OPENAI_API_KEY or OPENROUTER_API_KEY must be set")

    base = OpenRouterSettings(api_key=api_key, base_url=settings.OPENAI_BASE_URL)
    overrides = {
        "min_interval_seconds": getattr(args, "min_interval", None),
        "jitter_seconds": getattr(args, "jitter", None),
        "max_retries": getattr(args, "max_retries", None),
        "backoff_base_seconds": getattr(args, "backoff", None),
    }
    return replace(base, **{key: value for key, value in overrides.items() if value is not None})


def _passthrough_args(args: argparse.Namespace) -> list[str]:
    extra: list[str] = []
    metrics = getattr(args, "metrics", None)
    if metrics:
        extra += ["--metrics", *metrics]
    formats = getattr(args, "formats", None)
    if formats:
        extra += ["--formats", *formats]
    for flag, attribute in (
        ("--ocr-cache", "ocr_cache"),
        ("--corpus", "corpus"),
        ("--concurrency", "concurrency"),
        ("--min-interval", "min_interval"),
        ("--jitter", "jitter"),
        ("--max-retries", "max_retries"),
        ("--backoff", "backoff"),
    ):
        value = getattr(args, attribute, None)
        if value is not None:
            extra += [flag, str(value)]
    return extra


def _print_report_summary(
    report: dict[str, Any],
    args: argparse.Namespace | None = None,
) -> None:
    run = report["run"]
    sample_count = run["dataset"]["sample_count"]
    total_samples = run["dataset"].get("total_samples", sample_count)
    status = run.get("status", "completed")
    print(f"\n=== {run['name']} ===")
    print(
        f"dataset={run['dataset']['name']} samples={sample_count}/{total_samples} "
        f"mode={run['mode']} strategy={run['retrieval']['strategy']} status={status}"
    )
    if run.get("stop_reason"):
        print(f"stopped: {run['stop_reason']}")
    for metric, entry in report["aggregate"]["metrics"].items():
        mean = f"{entry['mean']:.4f}" if entry["mean"] is not None else "n/a"
        print(f"  {metric:24s} {mean}  ({entry['scored']}/{sample_count} scored)")
    usage = report["usage"]
    print(
        f"usage: {usage['request_count']} requests, {usage['total_tokens']} tokens, "
        f"${usage['cost_usd']:.4f}"
    )
    print("Artifacts:")
    for kind, path in report["artifacts"].items():
        print(f"  {kind:10s} {path}")
    checkpoint = report["artifacts"].get("checkpoint")
    if status != "completed" and checkpoint:
        fixture_flag = f" --fixture {args.fixture}" if args and args.fixture else ""
        print(
            "\nResume with:\n"
            f"  uv run ragas-eval evaluate --dataset {run['dataset']['path']} "
            f"--mode {run['mode']}{fixture_flag} --resume {checkpoint}"
        )


def _print_multiturn_report_summary(
    report: dict[str, Any],
    args: argparse.Namespace | None = None,
) -> None:
    run = report["run"]
    agg = report["aggregate"]
    conv_count = run["dataset"]["conversation_count"]
    total_convs = run["dataset"].get("total_conversations", conv_count)
    turn_count = run["dataset"]["turn_count"]
    status = run.get("status", "completed")
    print(f"\n=== {run['name']} (multi-turn) ===")
    print(
        f"dataset={run['dataset']['name']} conversations={conv_count}/{total_convs} "
        f"turns={turn_count} mode={run['mode']} strategy={run['retrieval']['strategy']} "
        f"status={status}"
    )
    if run.get("stop_reason"):
        print(f"stopped: {run['stop_reason']}")
    if agg["conversation_metrics"]:
        print("Conversation-level metrics:")
        for metric, entry in agg["conversation_metrics"].items():
            mean = f"{entry['mean']:.4f}" if entry["mean"] is not None else "n/a"
            print(
                f"  {metric:32s} {mean}  "
                f"(scored={entry['scored']}, skipped={entry['skipped']}, failed={entry['failed']})"
            )
    if agg["turn_metrics_macro"]:
        print("Per-turn RAG metrics (macro / micro):")
        for metric, macro in agg["turn_metrics_macro"].items():
            micro = agg["turn_metrics_micro"][metric]
            macro_mean = f"{macro['mean']:.4f}" if macro["mean"] is not None else "n/a"
            micro_mean = f"{micro['mean']:.4f}" if micro["mean"] is not None else "n/a"
            print(
                f"  {metric:32s} macro={macro_mean} ({macro['scored']}/{macro['skipped']}/{macro['failed']})  "
                f"micro={micro_mean} ({micro['scored']}/{micro['skipped']}/{micro['failed']})"
            )
    usage = report["usage"]
    print(
        f"usage: {usage['request_count']} requests, {usage['total_tokens']} tokens, "
        f"${usage['cost_usd']:.4f}"
    )
    print("Artifacts:")
    for kind, path in report["artifacts"].items():
        print(f"  {kind:10s} {path}")
    checkpoint = report["artifacts"].get("checkpoint")
    if status != "completed" and checkpoint:
        fixture_flag = f" --fixture {args.fixture}" if args and args.fixture else ""
        print(
            "\nResume with:\n"
            f"  uv run ragas-eval evaluate-multiturn --dataset {run['dataset']['path']} "
            f"--mode {run['mode']}{fixture_flag} --resume {checkpoint}"
        )


@contextmanager
def _install_interrupt_handler(
    stop_event: threading.Event,
) -> Iterator[Callable[[int, Any], None]]:
    """Gracefully stop on the first Ctrl+C so partial results flush; force exit on the second."""
    previous_int = signal.getsignal(signal.SIGINT)
    previous_term = signal.getsignal(signal.SIGTERM)

    def handle(signum: int, frame: Any) -> None:  # noqa: ARG001
        if not stop_event.is_set():
            stop_event.set()
            print(
                "\n[Interrupted] Finishing in-flight step and saving partial report... "
                "(press Ctrl+C again to force exit)",
                flush=True,
            )
            return
        print("\n[Force Exit] Completed samples are already saved in the checkpoint.", flush=True)
        os._exit(130)

    signal.signal(signal.SIGINT, handle)
    signal.signal(signal.SIGTERM, handle)
    try:
        yield handle
    finally:
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    )


def _force_exit(signum: int, frame: Any) -> None:  # noqa: ARG001
    print("\n[Interrupted] Exiting.", flush=True)
    os._exit(130)
