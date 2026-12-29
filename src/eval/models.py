"""Data types shared by dataset generation and evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

Mode = Literal["fixture", "live"]
DEFAULT_OUTPUT_DIR = Path("src/eval/reports")
DEFAULT_OCR_CACHE_DIR = Path("data/processed/ocr_cache")
DEFAULT_CONCURRENCY = 4
RAGAS_METRIC_NAMES = ("faithfulness", "context_recall", "factual_correctness")
ALL_METRIC_NAMES = (*RAGAS_METRIC_NAMES, "passage_recall")
CITATION_VALIDITY_METRIC = "citation_validity"
CITATION_ENTAILMENT_METRIC_NAMES = (
    "citation_recall",
    "citation_precision",
    "citation_f1",
    "alce_citation_recall",
    "alce_citation_precision",
    "alce_citation_f1",
)
CITATION_METRIC_NAMES = (CITATION_VALIDITY_METRIC, *CITATION_ENTAILMENT_METRIC_NAMES)
SINGLE_TURN_METRIC_NAMES = (*ALL_METRIC_NAMES, *CITATION_METRIC_NAMES)
SINGLE_TURN_METRIC_ALIASES = ("ragas", "all", "citation", "citation_entailment")
SINGLE_TURN_METRIC_CHOICES = (*SINGLE_TURN_METRIC_NAMES, *SINGLE_TURN_METRIC_ALIASES)
OUTPUT_FORMAT_NAMES = ("json", "csv", "markdown")
DEFAULT_OUTPUT_FORMATS = ("json",)


def resolve_output_formats(selected: Sequence[str] | None) -> tuple[str, ...]:
    """Normalize requested report formats, always retaining canonical ``json``."""
    if not selected:
        return DEFAULT_OUTPUT_FORMATS
    resolved: list[str] = ["json"]
    for raw in selected:
        if raw == "all":
            candidates = OUTPUT_FORMAT_NAMES
        elif raw in OUTPUT_FORMAT_NAMES:
            candidates = (raw,)
        else:
            raise ValueError(
                f"Unknown output format {raw!r}; "
                f"choose from {', '.join((*OUTPUT_FORMAT_NAMES, 'all'))}"
            )
        for name in candidates:
            if name not in resolved:
                resolved.append(name)
    return tuple(resolved)


def is_default_reports_dir(output_dir: Path) -> bool:
    """Return True when ``output_dir`` targets the shared root reports directory."""
    if output_dir == DEFAULT_OUTPUT_DIR:
        return True
    try:
        default_root = Path(__file__).resolve().parents[2] / DEFAULT_OUTPUT_DIR
        return output_dir.resolve() == default_root.resolve()
    except OSError:
        return False


def resolve_output_dir(
    output_dir: Path,
    *,
    dataset_name: str | None = None,
    strategy: str | None = None,
) -> Path:
    """Append ``<dataset_name>`` (and optional ``<strategy>``) under the shared reports root."""
    if not is_default_reports_dir(output_dir):
        return output_dir
    target = output_dir
    raw_dataset = dataset_name.strip() if dataset_name else ""
    cleaned_dataset = Path(raw_dataset).stem if raw_dataset else ""
    if cleaned_dataset and cleaned_dataset not in {".", ".."}:
        target = target / cleaned_dataset
    cleaned_strategy = strategy.strip() if strategy else ""
    if cleaned_strategy:
        target = target / cleaned_strategy
    return target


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
    skipped: dict[str, str] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    citation_audit: dict[str, Any] | None = None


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
    metrics: tuple[str, ...] | None = None
    ocr_cache_dir: Path | None = None
    corpus_path: Path | None = None
    output_formats: tuple[str, ...] = DEFAULT_OUTPUT_FORMATS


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
