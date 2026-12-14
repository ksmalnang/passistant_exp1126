"""Data types shared by dataset generation and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

Mode = Literal["fixture", "live"]
DEFAULT_OUTPUT_DIR = Path("src/eval/reports")
DEFAULT_CONCURRENCY = 4
REPORT_DIR_TIME_FORMAT = "%Y%m%d%H%M"


def is_default_reports_dir(output_dir: Path) -> bool:
    """Return True when ``output_dir`` targets the shared root reports directory."""
    if output_dir == DEFAULT_OUTPUT_DIR:
        return True
    try:
        default_root = Path(__file__).resolve().parents[2] / DEFAULT_OUTPUT_DIR
        return output_dir.resolve() == default_root.resolve()
    except OSError:
        return False


def resolve_output_dir(output_dir: Path, *, now: datetime | None = None) -> Path:
    """Append a local ``YYYYMMDDHHMM`` subfolder when targeting the shared reports root."""
    if not is_default_reports_dir(output_dir):
        return output_dir
    if now is None:
        current = datetime.now()
    elif now.tzinfo is not None:
        current = now.astimezone()
    else:
        current = now
    return output_dir / f"{current:{REPORT_DIR_TIME_FORMAT}}"


@dataclass(frozen=True)
class DatasetSample:
    """One evaluation sample in the testset schema.

    The testset carries only ground truth: the candidate answer and retrieved
    contexts are produced by the pipeline (live) or by a responses file (fixture).
    """

    id: str
    user_input: str
    reference: str
    reference_contexts: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SampleResult:
    """Pipeline output and RAGAS scores for one sample."""

    sample: DatasetSample
    response: str
    retrieved_contexts: list[str]
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class OpenRouterSettings:
    """Transport settings for the OpenRouter client."""

    api_key: str
    base_url: str = "https://openrouter.ai/api/v1"
    min_interval_seconds: float = 0.3
    jitter_seconds: float = 0.15
    max_retries: int = 6
    backoff_base_seconds: float = 2.0


@dataclass
class EvaluationConfig:
    """User-selected inputs for one evaluation run."""

    dataset_path: Path
    mode: Mode = "fixture"
    fixture_path: Path | None = None
    output_dir: Path = DEFAULT_OUTPUT_DIR
    run_name: str | None = None
    openrouter: OpenRouterSettings | None = None
    resume_from: Path | None = None
    concurrency: int = DEFAULT_CONCURRENCY


@dataclass(frozen=True)
class RunContext:
    """Runtime facts recorded alongside the scores for reproducibility."""

    strategy: str
    top_k: int
    judge_model: str
    embedding_model: str
    pipeline_model: str
    started_at: datetime
    duration_seconds: float
    collection: str = ""
    index_points: int | None = None
    index_manifest: str | None = None
    status: str = "completed"
    total_samples: int | None = None
    stop_reason: str | None = None
