"""Append-only JSONL checkpointing for resumable evaluations."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from src.eval.models import DatasetSample, SampleResult

logger = logging.getLogger(__name__)

CHECKPOINT_SUFFIX = ".checkpoint.jsonl"


def checkpoint_path_for(output_dir: Path, name: str) -> Path:
    """Return the checkpoint file paired with an evaluation run name."""
    return output_dir / f"{name}{CHECKPOINT_SUFFIX}"


def checkpoint_run_name(path: Path) -> str:
    """Extract the evaluation run name from a checkpoint path."""
    filename = path.name
    if filename.endswith(CHECKPOINT_SUFFIX):
        return filename[: -len(CHECKPOINT_SUFFIX)]
    return path.stem


def append_checkpoint(
    path: Path,
    result: SampleResult,
    *,
    scored: bool,
    usage: dict[str, Any] | None = None,
) -> None:
    """Append one sample snapshot to the checkpoint and flush immediately."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "id": result.sample.id,
        "user_input": result.sample.user_input,
        "response": result.response,
        "retrieved_contexts": list(result.retrieved_contexts),
        "retrieved_chunks": list(result.retrieved_chunks),
        "scores": dict(result.scores),
        "failures": dict(result.failures),
        "scored": scored,
    }
    if usage is not None:
        record["run_usage"] = usage
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def load_checkpoint(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Load checkpoint records keyed by sample id plus the latest cumulative usage.

    A truncated final line from an abrupt termination is ignored with a warning
    so previously flushed samples remain recoverable.
    """
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    raw_lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records: dict[str, dict[str, Any]] = {}
    last_usage: dict[str, Any] | None = None

    for index, line in enumerate(raw_lines):
        is_last = index == len(raw_lines) - 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            if is_last:
                logger.warning("Ignoring truncated trailing checkpoint line in %s: %s", path, exc)
                break
            raise ValueError(f"Corrupted checkpoint line {index + 1} in {path}: {exc.msg}") from exc
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError(f"Invalid checkpoint entry at line {index + 1} in {path}")
        records[row["id"]] = row
        if isinstance(row.get("run_usage"), dict):
            last_usage = row["run_usage"]

    return records, last_usage


def validate_checkpoint_samples(
    records: dict[str, dict[str, Any]],
    samples: list[DatasetSample],
) -> None:
    """Refuse to resume if checkpoint entries disagree with the current dataset."""
    by_id = {sample.id: sample for sample in samples}
    for sample_id, record in records.items():
        sample = by_id.get(sample_id)
        if sample is None:
            raise ValueError(
                f"Checkpoint sample {sample_id!r} does not match any sample in the dataset"
            )
        if record.get("user_input") != sample.user_input:
            raise ValueError(
                f"Checkpoint sample {sample_id!r} user_input does not match the dataset"
            )


def result_from_checkpoint(sample: DatasetSample, record: dict[str, Any]) -> SampleResult:
    """Reconstruct a SampleResult from a checkpoint row."""
    return SampleResult(
        sample=sample,
        response=str(record.get("response") or ""),
        retrieved_contexts=[str(text) for text in (record.get("retrieved_contexts") or [])],
        retrieved_chunks=list(record.get("retrieved_chunks") or []),
        scores={str(k): float(v) for k, v in (record.get("scores") or {}).items()},
        failures={str(k): str(v) for k, v in (record.get("failures") or {}).items()},
    )
