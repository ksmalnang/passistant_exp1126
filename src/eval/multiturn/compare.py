"""Compare multi-turn evaluation reports across retrieval strategies and run sweeps."""

from __future__ import annotations

import csv
import json
import logging
import os
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.eval.compare import (
    DEFAULT_STRATEGIES,
    _best,
    _deltas,
    _normalize_dataset_path,
    _number,
    _setting_warnings,
    _signed,
    _table,
    repo_root,
)
from src.eval.console import render_sweep_banner
from src.eval.models import DEFAULT_OUTPUT_FORMATS, resolve_output_dir, resolve_output_formats
from src.eval.multiturn.reporting import EVALUATION_TYPE

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1


def load_multiturn_reports(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Load multi-turn report JSON files, rejecting single-turn or invalid reports."""
    reports: list[dict[str, Any]] = []
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("evaluation_type") != EVALUATION_TYPE
            or "run" not in payload
            or "aggregate" not in payload
        ):
            raise ValueError(f"{path} is not a multi-turn RAGAS evaluation report")
        reports.append(payload)
    return reports


def build_multiturn_comparison(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Group multi-turn reports by dataset and strategy, comparing primary macro+conversation metrics."""
    datasets: dict[tuple[str, str], dict[str, Any]] = {}
    for report in reports:
        run = report["run"]
        dataset = run["dataset"]
        norm_path = _normalize_dataset_path(str(dataset.get("path") or ""))
        entry = datasets.setdefault(
            (dataset["name"], norm_path),
            {
                "dataset": dataset["name"],
                "path": norm_path,
                "conversation_count": dataset["conversation_count"],
                "turn_count": dataset["turn_count"],
                "strategies": {},
            },
        )
        strategy = run["retrieval"]["strategy"]
        previous = entry["strategies"].get(strategy)
        if previous is not None and run["started_at"] <= previous["started_at"]:
            continue
        entry["conversation_count"] = dataset["conversation_count"]
        entry["turn_count"] = dataset["turn_count"]
        entry["strategies"][strategy] = {
            "run": run["name"],
            "started_at": run["started_at"],
            "metrics": report["aggregate"]["metrics"],
            "turn_metrics_micro": report["aggregate"].get("turn_metrics_micro", {}),
            "settings": {"top_k": run["retrieval"]["top_k"], "judge": run["models"]["judge"]},
        }

    for entry in datasets.values():
        metrics = sorted(
            {metric for payload in entry["strategies"].values() for metric in payload["metrics"]}
        )
        entry["metrics"] = metrics
        entry["best"] = {metric: _best(entry["strategies"], metric) for metric in metrics}
        entry["delta_vs_baseline"] = _deltas(entry)
        entry["warnings"] = _setting_warnings(entry["strategies"])

    return {
        "schema_version": SCHEMA_VERSION,
        "evaluation_type": EVALUATION_TYPE,
        "generated_at": datetime.now(UTC).isoformat(),
        "datasets": list(datasets.values()),
    }


def render_multiturn_comparison_markdown(comparison: dict[str, Any]) -> str:
    """Render multi-turn strategy comparison as Markdown tables."""
    lines = ["# Multi-turn retrieval strategy comparison", ""]
    for entry in comparison["datasets"]:
        strategies = list(entry["strategies"])
        lines += [
            f"## {entry['dataset']} ({entry['conversation_count']} conversations, {entry['turn_count']} turns)",
            "",
            _table(
                ["metric", *strategies, "best"],
                [
                    [
                        metric,
                        *[
                            _number(
                                entry["strategies"][name]["metrics"].get(metric, {}).get("mean")
                            )
                            for name in strategies
                        ],
                        str(entry["best"].get(metric) or "-"),
                    ]
                    for metric in entry["metrics"]
                ],
            ),
        ]
        for warning in entry.get("warnings", []):
            lines.append(f"> Warning: {warning}")
        delta = entry.get("delta_vs_baseline") or {}
        if delta.get("strategies"):
            lines += [
                "",
                f"### Delta vs {delta['baseline']}",
                "",
                _table(
                    ["metric", *delta["strategies"]],
                    [
                        [
                            metric,
                            *[
                                _signed(values.get(metric))
                                for values in delta["strategies"].values()
                            ],
                        ]
                        for metric in entry["metrics"]
                    ],
                ),
            ]
        lines.append("")
    return "\n".join(lines)


def write_multiturn_comparison(
    comparison: dict[str, Any],
    output_dir: Path,
    name: str | None = None,
    *,
    formats: Sequence[str] = DEFAULT_OUTPUT_FORMATS,
) -> dict[str, Path]:
    """Write multi-turn comparison artifacts in the requested formats (JSON always)."""
    stem = name or f"comparison_multiturn_{datetime.now(UTC):%Y%m%d_%H%M%S}"
    datasets = comparison.get("datasets") or []
    dataset_name = (
        Path(str(datasets[0].get("dataset") or "").strip()).stem if len(datasets) == 1 else None
    )
    output_dir = resolve_output_dir(output_dir, dataset_name=dataset_name or None)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_formats = resolve_output_formats(formats)
    paths: dict[str, Path] = {"json": output_dir / f"{stem}.json"}
    if "csv" in selected_formats:
        paths["csv"] = output_dir / f"{stem}.csv"
    if "markdown" in selected_formats:
        paths["markdown"] = output_dir / f"{stem}.md"

    paths["json"].write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
    if "markdown" in paths:
        paths["markdown"].write_text(
            render_multiturn_comparison_markdown(comparison), encoding="utf-8"
        )
    if "csv" in paths:
        _write_csv(comparison, paths["csv"])
    logger.debug(
        "Wrote multi-turn comparison artifacts: %s",
        ", ".join(str(path) for path in paths.values()),
    )
    return paths


def sweep_multiturn_strategies(
    *,
    dataset: Path,
    strategies: Sequence[str] = DEFAULT_STRATEGIES,
    output_dir: Path,
    extra_args: Sequence[str] = (),
) -> list[Path]:
    """Run live multi-turn evaluation per retrieval strategy in isolated subprocesses."""
    root = repo_root()
    dataset = dataset.resolve()
    output_dir = resolve_output_dir(output_dir, dataset_name=dataset.stem)
    output_dir = output_dir if output_dir.is_absolute() else root / output_dir

    report_paths: list[Path] = []
    total_strategies = len(strategies)
    for index, strategy in enumerate(strategies, start=1):
        strategy_dir = output_dir / strategy
        run_name = f"{datetime.now(UTC):%Y%m%d_%H%M%S}_{dataset.stem}_{strategy}"
        command = [
            sys.executable,
            "-m",
            "src.eval",
            "evaluate-multiturn",
            "--dataset",
            str(dataset),
            "--mode",
            "live",
            "--output-dir",
            str(strategy_dir),
            "--run-name",
            run_name,
            *extra_args,
        ]
        render_sweep_banner(index, total_strategies, strategy, run_name, multi_turn=True)
        subprocess.run(
            command,
            cwd=root,
            env={**os.environ, "RETRIEVAL_STRATEGY": strategy},
            check=True,
        )
        report_paths.append(strategy_dir / f"{run_name}.json")
    return report_paths


def _write_csv(comparison: dict[str, Any], path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "dataset",
                "conversation_count",
                "turn_count",
                "strategy",
                "metric",
                "mean",
                "scored",
                "skipped",
                "failed",
                "best",
            ]
        )
        for entry in comparison["datasets"]:
            for strategy, payload in entry["strategies"].items():
                for metric in entry["metrics"]:
                    cell = payload["metrics"].get(metric) or {}
                    writer.writerow(
                        [
                            entry["dataset"],
                            entry["conversation_count"],
                            entry["turn_count"],
                            strategy,
                            metric,
                            cell.get("mean", ""),
                            cell.get("scored", ""),
                            cell.get("skipped", ""),
                            cell.get("failed", ""),
                            entry["best"].get(metric) or "",
                        ]
                    )
