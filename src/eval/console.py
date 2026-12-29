"""Console rendering, live progress tracking, and noise-controlled logging for evaluation CLI."""

from __future__ import annotations

import logging
import re
import threading
import time
import warnings
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

Verbosity = Literal["quiet", "normal", "verbose"]

METRIC_SHORT_NAMES: dict[str, str] = {
    "faithfulness": "faith",
    "context_recall": "ctx_rec",
    "factual_correctness(mode=f1)": "fact",
    "factual_correctness": "fact",
    "passage_recall": "pr",
    "agent_goal_accuracy": "goal",
    "agent_goal_accuracy_with_ref": "goal_ref",
    "agent_goal_accuracy_without_ref": "goal_noref",
    "topic_adherence(mode=f1)": "topic",
    "topic_adherence": "topic",
    "citation_validity": "cit_val",
    "citation_recall": "cit_rec",
    "citation_precision": "cit_prec",
    "citation_f1": "cit_f1",
    "alce_citation_recall": "alce_rec",
    "alce_citation_precision": "alce_prec",
    "alce_citation_f1": "alce_f1",
}

_THIRD_PARTY_LOGGERS = (
    "httpx",
    "httpcore",
    "openai",
    "qdrant_client",
    "urllib3",
    "datasets",
    "filelock",
    "huggingface_hub",
    "sentence_transformers",
    "fastembed",
    "neo4j",
    "langchain",
    "langchain_core",
    "langchain_openai",
    "langchain_community",
    "langgraph",
    "asyncio",
)
_APP_INTERNAL_LOGGERS = (
    "src.agent",
    "src.api",
    "src.clients",
    "src.config",
    "src.graph",
    "src.graphs",
    "src.guardrails",
    "src.services",
    "src.utils",
)
_MODE_SUFFIX_RE = re.compile(r"\(mode=[^)]+\)$")
_MAX_FAILURE_ROWS = 10
_MAX_LOWEST_ROWS = 5

_console: Console = Console(highlight=False)
_err_console: Console = Console(stderr=True, highlight=False)
_verbosity: Verbosity = "normal"
_logging_configured = False


def get_console() -> Console:
    return _console


def get_err_console() -> Console:
    return _err_console


def get_verbosity() -> Verbosity:
    return _verbosity


def short_metric_name(name: str) -> str:
    if name in METRIC_SHORT_NAMES:
        return METRIC_SHORT_NAMES[name]
    return _MODE_SUFFIX_RE.sub("", name)


def score_style(value: float | None) -> str:
    if value is None:
        return "dim"
    if value >= 0.80:
        return "green"
    if value >= 0.50:
        return "yellow"
    return "red"


def format_score(value: float | None, *, digits: int = 4) -> Text:
    if value is None:
        return Text("-", style="dim")
    return Text(f"{value:.{digits}f}", style=score_style(value))


def format_delta(value: float | None) -> Text:
    if value is None:
        return Text("-", style="dim")
    if value > 0:
        return Text(f"{value:+.4f}", style="green")
    if value < 0:
        return Text(f"{value:+.4f}", style="red")
    return Text(f"{value:+.4f}", style="dim")


def format_duration(seconds: float) -> str:
    total = max(seconds, 0.0)
    if total < 60.0:
        return f"{total:.1f}s"
    minutes, secs = divmod(int(total), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _format_clock(seconds: float) -> str:
    minutes, secs = divmod(int(max(seconds, 0.0)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _truncate(text: str, limit: int) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: max(limit - 3, 1)].rstrip() + "..."


def _short_logger_name(name: str) -> str:
    for prefix in ("src.eval.multiturn.", "src.eval.", "src."):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


class _EvalLogHandler(logging.Handler):
    """Route logging records through the shared Rich console so live progress bars never tear."""

    _LEVEL_STYLES = {
        logging.DEBUG: ("DEBUG", "dim cyan"),
        logging.INFO: ("INFO ", "cyan"),
        logging.WARNING: ("WARN ", "yellow"),
        logging.ERROR: ("ERROR", "bold red"),
        logging.CRITICAL: ("CRIT ", "bold magenta"),
    }

    def emit(self, record: logging.LogRecord) -> None:
        try:
            label, style = self._LEVEL_STYLES.get(
                record.levelno, (f"{record.levelname[:5]:<5}", "white")
            )
            stamp = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
            line = Text()
            line.append(f"{stamp} ", style="dim")
            line.append(label, style=style)
            line.append(f" {_short_logger_name(record.name):<16} ", style="dim")
            line.append(record.getMessage())
            if record.exc_info and record.exc_info[0] is not None:
                formatter = self.formatter or logging.Formatter()
                line.append("\n" + formatter.formatException(record.exc_info), style="red")
            target = _console if _console.is_terminal else _err_console
            target.print(line, soft_wrap=True)
        except Exception:
            self.handleError(record)


def configure_eval_logging(
    verbosity: Verbosity = "normal",
    *,
    console: Console | None = None,
    err_console: Console | None = None,
) -> None:
    """Configure evaluation logging with third-party and internal pipeline noise control."""
    global _console, _err_console, _verbosity, _logging_configured
    _verbosity = verbosity
    if console is not None:
        _console = console
    if err_console is not None:
        _err_console = err_console
    _logging_configured = True

    root = logging.getLogger()
    for existing in list(root.handlers):
        root.removeHandler(existing)
    handler = _EvalLogHandler()
    root.addHandler(handler)

    if verbosity == "quiet":
        root.setLevel(logging.ERROR)
        eval_level = logging.ERROR
        app_level = logging.ERROR
        third_party_level = logging.ERROR
        ragas_level = logging.CRITICAL
        warnings_level = logging.ERROR
    elif verbosity == "verbose":
        root.setLevel(logging.WARNING)
        eval_level = logging.INFO
        app_level = logging.INFO
        third_party_level = logging.WARNING
        ragas_level = logging.WARNING
        warnings_level = logging.WARNING
    else:
        root.setLevel(logging.WARNING)
        eval_level = logging.WARNING
        app_level = logging.ERROR
        third_party_level = logging.WARNING
        ragas_level = logging.CRITICAL
        warnings_level = logging.ERROR

    logging.getLogger("src.eval").setLevel(eval_level)
    for name in _APP_INTERNAL_LOGGERS:
        app_logger = logging.getLogger(name)
        app_logger.setLevel(app_level)
        app_logger.propagate = True
    for name in _THIRD_PARTY_LOGGERS:
        logging.getLogger(name).setLevel(third_party_level)
    logging.getLogger("ragas").setLevel(ragas_level)
    logging.getLogger("py.warnings").setLevel(warnings_level)

    if verbosity != "verbose":
        warnings.filterwarnings(
            "ignore",
            category=DeprecationWarning,
            module=r"^(ragas|langchain)",
        )


def reapply_eval_logging() -> None:
    """Restore eval logging after importing modules (such as src.agent) that call dictConfig."""
    if _logging_configured:
        configure_eval_logging(_verbosity, console=_console, err_console=_err_console)


def _is_quiet(verbosity: Verbosity | None = None) -> bool:
    return (verbosity or _verbosity) == "quiet"


def _resolve_console(console: Console | None) -> Console:
    return console if console is not None else _console


def _badge_text(status: str) -> Text:
    styles = {
        "OK": "bold green",
        "WARN": "bold yellow",
        "FAIL": "bold red",
        "RESUMED": "bold cyan",
    }
    return Text(f"{status:<7}", style=styles.get(status, "white"))


def _status_style(status: str) -> str:
    if status == "completed":
        return "bold green"
    if status == "interrupted":
        return "bold yellow"
    return "bold red"


def _compact_scores_text(
    scores: Mapping[str, float],
    failures: Mapping[str, str],
    *,
    skipped: Mapping[str, str] | None = None,
) -> Text:
    out = Text()
    first = True

    def _sep() -> None:
        nonlocal first
        if not first:
            out.append("  ")
        first = False

    for metric, value in scores.items():
        _sep()
        out.append(f"{short_metric_name(metric)}=", style="dim")
        out.append_text(format_score(value, digits=2))

    for metric in failures:
        if metric == "pipeline":
            continue
        _sep()
        out.append(f"{short_metric_name(metric)}=", style="dim")
        out.append("ERR", style="bold red")

    if skipped and not scores and not failures:
        reasons = list(dict.fromkeys(skipped.values()))
        _sep()
        if len(reasons) == 1:
            out.append(f"skipped ({reasons[0]})", style="dim")
        else:
            out.append(f"skipped ({len(skipped)})", style="dim")
    return out


class RunTracker:
    """Live Rich progress bar + clean scrolling per-sample/per-conversation event rows."""

    def __init__(
        self,
        total: int,
        label: str,
        *,
        usage: Any = None,
        console: Console | None = None,
        verbosity: Verbosity | None = None,
    ) -> None:
        self._total = max(total, 1)
        self._label = label
        self._usage = usage
        self._console = _resolve_console(console)
        self._verbosity = verbosity or _verbosity
        self._completed = 0
        self._ok = 0
        self._warn = 0
        self._fail = 0
        self._started_at = time.perf_counter()
        self._lock = threading.Lock()
        self._progress: Progress | None = None
        self._task_id: TaskID | None = None

    def __enter__(self) -> RunTracker:
        self._started_at = time.perf_counter()
        if self._verbosity != "quiet" and self._console.is_terminal:
            self._progress = Progress(
                SpinnerColumn(),
                TextColumn(f"[bold cyan]{self._label}[/bold cyan]"),
                BarColumn(bar_width=26),
                MofNCompleteColumn(),
                TaskProgressColumn(),
                TextColumn("•", style="dim"),
                TimeElapsedColumn(),
                TextColumn("ETA", style="dim"),
                TimeRemainingColumn(),
                TextColumn("{task.fields[status]}"),
                console=self._console,
                transient=True,
            )
            self._progress.start()
            self._task_id = self._progress.add_task(self._label, total=self._total, status="")
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._progress is not None:
            self._progress.stop()
            self._progress = None
            self._task_id = None

    def record_sample(
        self,
        result: Any,
        *,
        elapsed: float | None = None,
        resumed: bool = False,
    ) -> None:
        status = self._classify_sample(result, resumed=resumed)
        with self._lock:
            self._bump_counters(status)
            if self._verbosity != "quiet":
                line = self._format_sample_line(result, status=status, elapsed=elapsed)
                self._console.print(line, soft_wrap=True)
            self._update_bar()

    def record_conversation(
        self,
        result: Any,
        *,
        elapsed: float | None = None,
        resumed: bool = False,
    ) -> None:
        status = self._classify_conversation(result, resumed=resumed)
        with self._lock:
            self._bump_counters(status)
            if self._verbosity != "quiet":
                lines = self._format_conversation_lines(result, status=status, elapsed=elapsed)
                for line in lines:
                    self._console.print(line, soft_wrap=True)
            self._update_bar()

    def record_capture(
        self,
        sample_id: str,
        *,
        elapsed: float,
        context_count: int,
        failure: str | None = None,
    ) -> None:
        status = "FAIL" if failure else ("WARN" if context_count == 0 else "OK")
        with self._lock:
            self._bump_counters(status)
            if self._verbosity != "quiet":
                line = Text()
                self._append_prefix(line)
                line.append_text(_badge_text(status))
                line.append(" ")
                line.append(sample_id, style="bold")
                line.append(f"  {format_duration(elapsed):>5}", style="dim")
                line.append(f"  ctx={context_count}", style="dim")
                if failure:
                    line.append(f"  {_truncate(failure, 72)}", style="red")
                elif context_count == 0:
                    line.append("  no contexts", style="yellow")
                self._append_plain_footer(line)
                self._console.print(line, soft_wrap=True)
            self._update_bar()

    def _classify_sample(self, result: Any, *, resumed: bool) -> str:
        if resumed:
            return "RESUMED"
        failures = result.failures
        scores = result.scores
        if "pipeline" in failures or (failures and not scores):
            return "FAIL"
        if failures or any(score < 0.50 for score in scores.values()):
            return "WARN"
        return "OK"

    def _classify_conversation(self, result: Any, *, resumed: bool) -> str:
        if resumed:
            return "RESUMED"
        any_pipeline_failure = any("pipeline" in turn.failures for turn in result.turns)
        any_failure = bool(result.failures) or any(bool(turn.failures) for turn in result.turns)
        all_scores = [
            *result.scores.values(),
            *(val for turn in result.turns for val in turn.scores.values()),
        ]
        if any_pipeline_failure or (any_failure and not all_scores):
            return "FAIL"
        any_warning = any(bool(turn.retrieval_warning) for turn in result.turns)
        if any_failure or any_warning or any(score < 0.50 for score in all_scores):
            return "WARN"
        return "OK"

    def _bump_counters(self, status: str) -> None:
        self._completed += 1
        if status == "FAIL":
            self._fail += 1
        elif status == "WARN":
            self._warn += 1
        else:
            self._ok += 1

    def _status_field(self) -> str:
        parts = [f"[green]ok={self._ok}[/green]"]
        if self._warn:
            parts.append(f"[yellow]warn={self._warn}[/yellow]")
        if self._fail:
            parts.append(f"[red]fail={self._fail}[/red]")
        cost = self._current_cost()
        if cost > 0:
            parts.append(f"[dim]${cost:.4f}[/dim]")
        return " • " + " ".join(parts)

    def _current_cost(self) -> float:
        if self._usage is None:
            return 0.0
        if hasattr(self._usage, "as_dict"):
            return float(self._usage.as_dict().get("cost_usd", 0.0))
        if isinstance(self._usage, Mapping):
            return float(self._usage.get("cost_usd", 0.0))
        return 0.0

    def _update_bar(self) -> None:
        if self._progress is not None and self._task_id is not None:
            self._progress.update(
                self._task_id,
                completed=self._completed,
                status=self._status_field(),
            )

    def _append_prefix(self, line: Text) -> None:
        if self._console.is_terminal:
            line.append("  ")
            return
        width = len(str(self._total))
        line.append(f"[{self._completed:>{width}}/{self._total}] ", style="dim")

    def _append_plain_footer(self, line: Text) -> None:
        if self._console.is_terminal:
            return
        elapsed = time.perf_counter() - self._started_at
        remaining = max(self._total - self._completed, 0)
        eta = (elapsed / self._completed * remaining) if self._completed else 0.0
        cost = self._current_cost()
        cost_part = f" ${cost:.4f}" if cost > 0 else ""
        line.append(
            f"  | {_format_clock(elapsed)} eta {_format_clock(eta)}{cost_part}",
            style="dim",
        )

    def _format_sample_line(
        self,
        result: Any,
        *,
        status: str,
        elapsed: float | None,
    ) -> Text:
        line = Text()
        self._append_prefix(line)
        line.append_text(_badge_text(status))
        line.append(" ")
        line.append(str(result.sample.id), style="bold")
        if elapsed is not None:
            line.append(f"  {format_duration(elapsed):>5}", style="dim")
        line.append(f"  ctx={len(result.retrieved_contexts)}", style="dim")

        if "pipeline" in result.failures:
            line.append(f"  pipeline: {_truncate(result.failures['pipeline'], 72)}", style="red")
        else:
            scores_text = _compact_scores_text(
                result.scores,
                result.failures,
                skipped=getattr(result, "skipped", None),
            )
            if scores_text.plain:
                line.append("  ")
                line.append_text(scores_text)
            elif not result.retrieved_contexts:
                line.append("  no contexts", style="dim")
            non_pipeline = [
                (metric, reason)
                for metric, reason in result.failures.items()
                if metric != "pipeline"
            ]
            if non_pipeline:
                metric, reason = non_pipeline[0]
                suffix = f" (+{len(non_pipeline) - 1})" if len(non_pipeline) > 1 else ""
                line.append(
                    f"  [{short_metric_name(metric)}: {_truncate(reason, 48)}{suffix}]",
                    style="yellow",
                )

        self._append_plain_footer(line)
        return line

    def _format_conversation_lines(
        self,
        result: Any,
        *,
        status: str,
        elapsed: float | None,
    ) -> list[Text]:
        header = Text()
        self._append_prefix(header)
        header.append_text(_badge_text(status))
        header.append(" ")
        header.append(str(result.conversation.id), style="bold")
        if elapsed is not None:
            header.append(f"  {format_duration(elapsed):>5}", style="dim")
        header.append(f"  ({len(result.turns)}t)", style="dim")

        conv_scores_text = _compact_scores_text(
            result.scores, result.failures, skipped=result.skipped
        )
        if conv_scores_text.plain:
            header.append("  ")
            header.append_text(conv_scores_text)

        macro = _conversation_turn_macro(result.turns)
        if macro:
            header.append("  | macro: ", style="dim")
            header.append_text(_compact_scores_text(macro, {}))

        self._append_plain_footer(header)

        lines = [header]
        ascii_tree = self._console.legacy_windows or not self._console.is_terminal
        mid_branch = "|- " if ascii_tree else "├─ "
        end_branch = "`- " if ascii_tree else "└─ "
        indent = " " * (10 if self._console.is_terminal else len(str(self._total)) * 2 + 12)

        turn_type_width = max(
            (len(str(turn.turn.metadata.get("turn_type") or "-")) for turn in result.turns),
            default=1,
        )
        intent_width = max(
            (len(str(turn.intent or "-")) for turn in result.turns),
            default=1,
        )
        has_intents = any(turn.intent for turn in result.turns)

        for idx, turn in enumerate(result.turns):
            branch = end_branch if idx == len(result.turns) - 1 else mid_branch
            sub = Text()
            sub.append(f"{indent}{branch}", style="dim")
            sub.append(f"t{turn.turn_index} ", style="bold dim")
            turn_type = str(turn.turn.metadata.get("turn_type") or "-")
            sub.append(
                f"{turn_type:<{turn_type_width}}", style="cyan" if turn_type != "-" else "dim"
            )
            if has_intents:
                intent = str(turn.intent or "-")
                sub.append(f"  intent={intent:<{intent_width}}", style="dim")
            sub.append(f"  ctx={len(turn.retrieved_contexts)}", style="dim")

            if "pipeline" in turn.failures:
                sub.append(
                    f"  FAIL pipeline: {_truncate(turn.failures['pipeline'], 64)}",
                    style="red",
                )
            else:
                turn_scores = _compact_scores_text(turn.scores, turn.failures, skipped=turn.skipped)
                if turn_scores.plain:
                    sub.append("  ")
                    sub.append_text(turn_scores)
                non_pipeline = [
                    (metric, reason)
                    for metric, reason in turn.failures.items()
                    if metric != "pipeline"
                ]
                if non_pipeline:
                    metric, reason = non_pipeline[0]
                    sub.append(
                        f"  [{short_metric_name(metric)}: {_truncate(reason, 44)}]",
                        style="yellow",
                    )
            lines.append(sub)
        return lines


def _conversation_turn_macro(turns: Sequence[Any]) -> dict[str, float]:
    by_metric: dict[str, list[float]] = {}
    for turn in turns:
        for metric, value in turn.scores.items():
            by_metric.setdefault(metric, []).append(value)
    return {metric: sum(values) / len(values) for metric, values in sorted(by_metric.items())}


def render_run_header(
    *,
    title: str,
    run_name: str,
    dataset_label: str,
    mode: str,
    strategy: str,
    top_k: int,
    metrics: Sequence[str],
    judge_model: str,
    pipeline_model: str,
    concurrency: int,
    output_dir: Path,
    resumed_count: int = 0,
    total_count: int | None = None,
    console: Console | None = None,
) -> None:
    if _is_quiet():
        return
    out = _resolve_console(console)
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold dim", no_wrap=True)
    grid.add_column()
    grid.add_row(
        "Dataset", Text(f"{dataset_label}  |  mode={mode}  |  strategy={strategy} (top_k={top_k})")
    )
    grid.add_row("Metrics", Text(", ".join(metrics)))
    grid.add_row("Models", Text(f"judge={judge_model}  |  pipeline={pipeline_model}"))
    runtime = f"concurrency={concurrency}  |  output={output_dir}"
    if resumed_count:
        denom = f"/{total_count}" if total_count is not None else ""
        runtime = f"resumed={resumed_count}{denom}  |  " + runtime
    grid.add_row("Runtime", Text(runtime, style="dim"))
    out.print(
        Panel(
            grid,
            title=Text(f"{title} · {run_name}", style="bold cyan"),
            title_align="left",
            border_style="cyan",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


def render_evaluation_summary(
    report: Mapping[str, Any],
    *,
    fixture_path: Path | None = None,
    console: Console | None = None,
) -> None:
    out = _resolve_console(console)
    run = report["run"]
    samples = report.get("samples") or []
    sample_count = run["dataset"]["sample_count"]
    total_samples = run["dataset"].get("total_samples", sample_count)
    status = str(run.get("status", "completed"))

    out.print()
    out.print(
        Rule(
            title=Text.assemble(
                (f"Summary · {run['name']} ", "bold"),
                (f"[{status.upper()}]", _status_style(status)),
            ),
            style="cyan" if status == "completed" else "yellow",
            align="left",
        )
    )

    meta = Table.grid(padding=(0, 2))
    meta.add_column(style="bold dim", no_wrap=True)
    meta.add_column()
    meta.add_row(
        "Run",
        Text(
            f"dataset={run['dataset']['name']} ({sample_count}/{total_samples} samples)  "
            f"mode={run['mode']}  strategy={run['retrieval']['strategy']} (top_k={run['retrieval']['top_k']})  "
            f"duration={format_duration(float(run.get('duration_seconds', 0.0)))}"
        ),
    )
    meta.add_row(
        "Models",
        Text(
            f"judge={run['models']['judge']}  embedding={run['models']['embedding']}  "
            f"pipeline={run['models']['pipeline']}",
            style="dim",
        ),
    )
    if run.get("stop_reason"):
        meta.add_row("Stopped", Text(str(run["stop_reason"]), style="bold red"))
    out.print(meta)

    agg_metrics = report["aggregate"]["metrics"]
    if agg_metrics:
        table = Table(
            title="Aggregate Metrics",
            title_justify="left",
            box=box.SIMPLE_HEAD,
            header_style="bold",
            pad_edge=False,
        )
        table.add_column("Metric", no_wrap=True)
        table.add_column("Mean", justify="right", no_wrap=True)
        table.add_column("Scored", justify="right", no_wrap=True)
        table.add_column("Failed", justify="right", no_wrap=True)
        for metric, entry in agg_metrics.items():
            failed_count = sum(1 for sample in samples if metric in (sample.get("failures") or {}))
            table.add_row(
                Text(metric),
                format_score(entry.get("mean"), digits=4),
                Text(f"{entry['scored']}/{sample_count}"),
                Text(str(failed_count), style="red" if failed_count else "dim"),
            )
        out.print()
        out.print(table)

    citation_summary = report["aggregate"].get("citation_summary")
    if isinstance(citation_summary, Mapping):
        _render_citation_summary(out, citation_summary)

    failure_rows = [
        (str(sample["id"]), str(metric), str(reason))
        for sample in samples
        for metric, reason in (sample.get("failures") or {}).items()
    ]
    if failure_rows:
        _render_failures_table(out, failure_rows, id_header="Sample")

    lowest_rows = _lowest_single_turn_samples(samples)
    if lowest_rows:
        low_table = Table(
            title=f"Lowest-Scoring Samples (top {len(lowest_rows)})",
            title_justify="left",
            box=box.SIMPLE_HEAD,
            header_style="bold",
            pad_edge=False,
        )
        low_table.add_column("ID", style="bold", no_wrap=True)
        low_table.add_column("Avg", justify="right", no_wrap=True)
        low_table.add_column("Scores", no_wrap=True)
        low_table.add_column("Question")
        for sample_id, avg, scores, question in lowest_rows:
            low_table.add_row(
                Text(sample_id),
                format_score(avg, digits=4),
                _compact_scores_text(scores, {}),
                Text(_truncate(question, 56), style="dim"),
            )
        out.print(low_table)

    _render_usage_and_artifacts(
        out,
        report["usage"],
        report.get("artifacts") or {},
        resume_command=_build_resume_command(
            subcommand="evaluate",
            report=report,
            fixture_path=fixture_path,
        ),
    )


def render_multiturn_summary(
    report: Mapping[str, Any],
    *,
    fixture_path: Path | None = None,
    console: Console | None = None,
) -> None:
    out = _resolve_console(console)
    run = report["run"]
    agg = report["aggregate"]
    conversations = report.get("conversations") or []
    conv_count = run["dataset"]["conversation_count"]
    total_convs = run["dataset"].get("total_conversations", conv_count)
    turn_count = run["dataset"]["turn_count"]
    status = str(run.get("status", "completed"))

    out.print()
    out.print(
        Rule(
            title=Text.assemble(
                (f"Multi-Turn Summary · {run['name']} ", "bold"),
                (f"[{status.upper()}]", _status_style(status)),
            ),
            style="cyan" if status == "completed" else "yellow",
            align="left",
        )
    )

    meta = Table.grid(padding=(0, 2))
    meta.add_column(style="bold dim", no_wrap=True)
    meta.add_column()
    meta.add_row(
        "Run",
        Text(
            f"dataset={run['dataset']['name']} ({conv_count}/{total_convs} convs, {turn_count} turns)  "
            f"mode={run['mode']}  strategy={run['retrieval']['strategy']} (top_k={run['retrieval']['top_k']})  "
            f"duration={format_duration(float(run.get('duration_seconds', 0.0)))}"
        ),
    )
    meta.add_row(
        "Models",
        Text(
            f"judge={run['models']['judge']}  embedding={run['models']['embedding']}  "
            f"pipeline={run['models']['pipeline']}",
            style="dim",
        ),
    )
    if run.get("stop_reason"):
        meta.add_row("Stopped", Text(str(run["stop_reason"]), style="bold red"))
    out.print(meta)

    if agg.get("conversation_metrics"):
        conv_table = Table(
            title="Conversation-Level Metrics",
            title_justify="left",
            box=box.SIMPLE_HEAD,
            header_style="bold",
            pad_edge=False,
        )
        conv_table.add_column("Metric", no_wrap=True)
        conv_table.add_column("Mean", justify="right", no_wrap=True)
        conv_table.add_column("Scored", justify="right", no_wrap=True)
        conv_table.add_column("Skipped", justify="right", no_wrap=True)
        conv_table.add_column("Failed", justify="right", no_wrap=True)
        for metric, entry in agg["conversation_metrics"].items():
            conv_table.add_row(
                Text(metric),
                format_score(entry.get("mean"), digits=4),
                Text(str(entry["scored"])),
                Text(str(entry["skipped"]), style="dim"),
                Text(str(entry["failed"]), style="red" if entry["failed"] else "dim"),
            )
        out.print()
        out.print(conv_table)

    if agg.get("turn_metrics_macro"):
        turn_table = Table(
            title="Per-Turn RAG Metrics (Macro vs Micro)",
            title_justify="left",
            box=box.SIMPLE_HEAD,
            header_style="bold",
            pad_edge=False,
        )
        turn_table.add_column("Metric", no_wrap=True)
        turn_table.add_column("Macro", justify="right", no_wrap=True)
        turn_table.add_column("Macro (S/Sk/F)", justify="right", no_wrap=True)
        turn_table.add_column("Micro", justify="right", no_wrap=True)
        turn_table.add_column("Micro (S/Sk/F)", justify="right", no_wrap=True)
        for metric, macro in agg["turn_metrics_macro"].items():
            micro = agg["turn_metrics_micro"][metric]
            turn_table.add_row(
                Text(metric),
                format_score(macro.get("mean"), digits=4),
                Text(
                    f"{macro['scored']}/{macro['skipped']}/{macro['failed']}",
                    style="red" if macro["failed"] else "dim",
                ),
                format_score(micro.get("mean"), digits=4),
                Text(
                    f"{micro['scored']}/{micro['skipped']}/{micro['failed']}",
                    style="red" if micro["failed"] else "dim",
                ),
            )
        out.print()
        out.print(turn_table)

    citation_summary = agg.get("citation_summary")
    if isinstance(citation_summary, Mapping):
        _render_citation_summary(out, citation_summary)

    failure_rows: list[tuple[str, str, str]] = []
    for conv in conversations:
        conv_id = str(conv["id"])
        for metric, reason in (conv.get("failures") or {}).items():
            failure_rows.append((conv_id, str(metric), str(reason)))
        for turn in conv.get("turns") or []:
            target = f"{conv_id}#t{turn['turn_index']}"
            for metric, reason in (turn.get("failures") or {}).items():
                failure_rows.append((target, str(metric), str(reason)))
    if failure_rows:
        _render_failures_table(out, failure_rows, id_header="Target")

    lowest_turns = _lowest_multiturn_turns(conversations)
    if lowest_turns:
        low_table = Table(
            title=f"Lowest-Scoring Turns (top {len(lowest_turns)})",
            title_justify="left",
            box=box.SIMPLE_HEAD,
            header_style="bold",
            pad_edge=False,
        )
        low_table.add_column("Turn", style="bold", no_wrap=True)
        low_table.add_column("Type", style="cyan", no_wrap=True)
        low_table.add_column("Avg", justify="right", no_wrap=True)
        low_table.add_column("Scores", no_wrap=True)
        low_table.add_column("Question")
        for target, turn_type, avg, scores, question in lowest_turns:
            low_table.add_row(
                Text(target),
                Text(turn_type),
                format_score(avg, digits=4),
                _compact_scores_text(scores, {}),
                Text(_truncate(question, 50), style="dim"),
            )
        out.print(low_table)
    else:
        lowest_convs = _lowest_multiturn_conversations(conversations)
        if lowest_convs:
            low_table = Table(
                title=f"Lowest-Scoring Conversations (top {len(lowest_convs)})",
                title_justify="left",
                box=box.SIMPLE_HEAD,
                header_style="bold",
                pad_edge=False,
            )
            low_table.add_column("ID", style="bold", no_wrap=True)
            low_table.add_column("Category", style="cyan", no_wrap=True)
            low_table.add_column("Avg", justify="right", no_wrap=True)
            low_table.add_column("Scores", no_wrap=True)
            for conv_id, category, avg, scores in lowest_convs:
                low_table.add_row(
                    Text(conv_id),
                    Text(category),
                    format_score(avg, digits=4),
                    _compact_scores_text(scores, {}),
                )
            out.print(low_table)

    _render_usage_and_artifacts(
        out,
        report["usage"],
        report.get("artifacts") or {},
        resume_command=_build_resume_command(
            subcommand="evaluate-multiturn",
            report=report,
            fixture_path=fixture_path,
        ),
    )


def render_comparison(
    comparison: Mapping[str, Any],
    artifacts: Mapping[str, Path | str],
    *,
    multi_turn: bool = False,
    console: Console | None = None,
) -> None:
    out = _resolve_console(console)
    heading = "Multi-Turn Strategy Comparison" if multi_turn else "Retrieval Strategy Comparison"
    out.print()
    out.print(Rule(title=Text(heading, style="bold cyan"), style="cyan", align="left"))

    for entry in comparison.get("datasets") or []:
        strategies = list(entry["strategies"])
        if multi_turn:
            subtitle = (
                f"{entry['dataset']} "
                f"({entry['conversation_count']} conversations, {entry['turn_count']} turns)"
            )
        else:
            subtitle = f"{entry['dataset']} ({entry['sample_count']} samples)"

        table = Table(
            title=subtitle,
            title_justify="left",
            box=box.SIMPLE_HEAD,
            header_style="bold",
            pad_edge=False,
        )
        table.add_column("Metric", no_wrap=True)
        for name in strategies:
            table.add_column(name, justify="right", no_wrap=True)
        table.add_column("Best", style="bold cyan", no_wrap=True)

        for metric in entry["metrics"]:
            best_name = entry["best"].get(metric)
            cells: list[Text] = [Text(metric)]
            for name in strategies:
                val = entry["strategies"][name]["metrics"].get(metric, {}).get("mean")
                cell = format_score(val, digits=4)
                if best_name == name and val is not None:
                    cell.stylize("bold")
                cells.append(cell)
            cells.append(Text(str(best_name or "-"), style="bold cyan" if best_name else "dim"))
            table.add_row(*cells)
        out.print()
        out.print(table)

        for warning in entry.get("warnings") or []:
            out.print(Text(f"  Warning: {warning}", style="bold yellow"))

        delta = entry.get("delta_vs_baseline") or {}
        if delta.get("strategies"):
            delta_table = Table(
                title=f"Delta vs {delta['baseline']}",
                title_justify="left",
                box=box.SIMPLE_HEAD,
                header_style="bold",
                pad_edge=False,
            )
            delta_table.add_column("Metric", no_wrap=True)
            for name in delta["strategies"]:
                delta_table.add_column(name, justify="right", no_wrap=True)
            for metric in entry["metrics"]:
                delta_table.add_row(
                    Text(metric),
                    *[format_delta(values.get(metric)) for values in delta["strategies"].values()],
                )
            out.print(delta_table)

    if artifacts:
        _render_artifacts_table(out, artifacts, title="Comparison Artifacts")


def render_sweep_banner(
    index: int,
    total: int,
    strategy: str,
    run_name: str,
    *,
    multi_turn: bool = False,
    console: Console | None = None,
) -> None:
    if _is_quiet():
        return
    out = _resolve_console(console)
    kind = "Multi-Turn Sweep" if multi_turn else "Sweep"
    out.print()
    out.print(
        Rule(
            title=Text.assemble(
                (f"{kind} [{index}/{total}] ", "bold cyan"),
                (f"strategy={strategy} ", "bold"),
                (f"· {run_name}", "dim"),
            ),
            style="cyan",
            align="left",
        )
    )


def render_validate_stats(
    dataset_path: Path,
    stats: Mapping[str, Any],
    *,
    multi_turn: bool = False,
    console: Console | None = None,
) -> None:
    out = _resolve_console(console)
    title = "Multi-Turn Dataset Valid" if multi_turn else "Dataset Valid"
    overview = Table.grid(padding=(0, 2))
    overview.add_column(style="bold dim", no_wrap=True)
    overview.add_column()
    overview.add_row("Dataset", Text(str(dataset_path)))

    if not multi_turn:
        overview.add_row(
            "Counts",
            Text(
                f"samples={stats['samples']}  |  "
                f"with_reference_contexts={stats['with_reference_contexts']}/{stats['samples']}  |  "
                f"total_reference_contexts={stats['reference_contexts']}"
            ),
        )
        dist_fields = (
            "question_type",
            "topic",
            "answerable",
            "author",
            "dataset_version",
            "source_doc_version",
        )
    else:
        overview.add_row(
            "Counts",
            Text(
                f"conversations={stats['conversations']}  |  turns={stats['total_turns']} "
                f"(min={stats['min_turns']}, avg={stats['avg_turns']}, max={stats['max_turns']})"
            ),
        )
        overview.add_row(
            "Turns",
            Text(
                f"evaluative={stats['evaluative_turns']}  |  "
                f"non_evaluative={stats['non_evaluative_turns']}  |  "
                f"unanswerable={stats['unanswerable_turns']}"
            ),
        )
        overview.add_row(
            "Coverage",
            Text(
                f"turn_ref={stats['turns_with_reference']}/{stats['total_turns']}  |  "
                f"turn_ctx={stats['turns_with_reference_contexts']}/{stats['total_turns']}  |  "
                f"standalone={stats['turns_with_standalone_query']}/{stats['total_turns']}  |  "
                f"conv_ref={stats['conversations_with_reference']}/{stats['conversations']}  |  "
                f"topics={stats['conversations_with_reference_topics']}/{stats['conversations']}"
            ),
        )
        dist_fields = ("category", "topic", "dataset_version", "turn_type", "answerable")

    out.print(
        Panel(
            overview,
            title=Text(title, style="bold green"),
            title_align="left",
            border_style="green",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )

    if multi_turn and stats.get("expected_skips"):
        skips_table = Table(
            title="Expected Metric Skips",
            title_justify="left",
            box=box.SIMPLE_HEAD,
            header_style="bold",
            pad_edge=False,
        )
        skips_table.add_column("Reason")
        skips_table.add_column("Count", justify="right", no_wrap=True)
        for key, value in stats["expected_skips"].items():
            skips_table.add_row(
                Text(key.replace("_", " ")),
                Text(str(value), style="yellow" if value else "dim"),
            )
        out.print(skips_table)

    dist_rows = [
        (field, ", ".join(f"{k}={v}" for k, v in counts.items()))
        for field in dist_fields
        if isinstance((counts := stats.get(field)), Mapping) and counts
    ]
    if dist_rows:
        dist_table = Table(
            title="Metadata Distribution",
            title_justify="left",
            box=box.SIMPLE_HEAD,
            header_style="bold",
            pad_edge=False,
        )
        dist_table.add_column("Field", style="bold", no_wrap=True)
        dist_table.add_column("Values")
        for field, summary in dist_rows:
            dist_table.add_row(Text(field), Text(summary))
        out.print(dist_table)


def render_validation_errors(
    dataset_path: Path,
    errors: Sequence[str],
    *,
    console: Console | None = None,
) -> None:
    out = console if console is not None else _err_console
    lines = [Text(f"  - {error}", style="red") for error in errors]
    out.print(
        Panel(
            Group(*lines),
            title=Text(
                f"Validation Failed · {dataset_path} ({len(errors)} error(s))", style="bold red"
            ),
            title_align="left",
            border_style="red",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


def render_build_header(
    *,
    output_path: Path,
    testset_size: int,
    sample_size: int,
    collection: str,
    capture_pipeline: bool,
    seed: int,
    console: Console | None = None,
) -> None:
    if _is_quiet():
        return
    out = _resolve_console(console)
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold dim", no_wrap=True)
    grid.add_column()
    grid.add_row("Output", Text(str(output_path)))
    grid.add_row(
        "Plan",
        Text(
            f"testset_size={testset_size}  |  sample_size={sample_size} chunks  |  "
            f"collection={collection}"
        ),
    )
    grid.add_row(
        "Options",
        Text(f"capture_pipeline={capture_pipeline}  |  seed={seed}", style="dim"),
    )
    out.print(
        Panel(
            grid,
            title=Text("Build Dataset", style="bold cyan"),
            title_align="left",
            border_style="cyan",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


def render_build_phase(
    step: int,
    total_steps: int,
    label: str,
    detail: str = "",
    *,
    console: Console | None = None,
) -> None:
    if _is_quiet():
        return
    out = _resolve_console(console)
    title = Text.assemble((f"Phase [{step}/{total_steps}] ", "bold cyan"), (label, "bold"))
    if detail:
        title.append(f" · {detail}", style="dim")
    out.print()
    out.print(Rule(title=title, style="cyan", align="left"))


def render_build_summary(
    *,
    sample_count: int,
    output_path: Path,
    responses_path: Path | None,
    pipeline_failures: int,
    usage: Mapping[str, Any],
    duration_seconds: float,
    console: Console | None = None,
) -> None:
    out = _resolve_console(console)
    out.print()
    out.print(
        Rule(
            title=Text("Build Dataset Summary [COMPLETED]", style="bold green"),
            style="green",
            align="left",
        )
    )
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold dim", no_wrap=True)
    grid.add_column()
    grid.add_row(
        "Result",
        Text(f"samples={sample_count}  |  duration={format_duration(duration_seconds)}"),
    )
    if pipeline_failures:
        grid.add_row(
            "Warnings",
            Text(
                f"{pipeline_failures} sample(s) flagged with metadata.pipeline_failure",
                style="yellow",
            ),
        )
    out.print(grid)

    artifacts: dict[str, Path] = {"dataset": output_path}
    if responses_path is not None:
        artifacts["responses"] = responses_path
    _render_usage_and_artifacts(out, usage, artifacts)


def render_interrupt_notice(*, force: bool = False, console: Console | None = None) -> None:
    out = console if console is not None else _err_console
    if force:
        out.print(
            Text(
                "\n[Force Exit] Completed items are already saved in the checkpoint.",
                style="bold red",
            )
        )
    else:
        out.print(
            Text(
                "\n[Interrupted] Finishing in-flight step and saving partial report... "
                "(press Ctrl+C again to force exit)",
                style="bold yellow",
            )
        )


def _render_citation_summary(out: Console, summary: Mapping[str, Any]) -> None:
    qian = summary.get("qian_micro") or {}
    alce = summary.get("alce_micro") or {}
    validity = summary.get("validity_micro") or {}
    verdicts = summary.get("verdict_distribution") or {}
    stmt_v = verdicts.get("statement_level") or {}
    pair_v = verdicts.get("citation_pair_level") or {}

    if summary.get("evaluated_items"):
        table = Table(
            title="Citation Summary (Dataset-Level Micro)",
            title_justify="left",
            box=box.SIMPLE_HEAD,
            header_style="bold",
            pad_edge=False,
        )
        table.add_column("Framework", no_wrap=True)
        table.add_column("Recall", justify="right", no_wrap=True)
        table.add_column("Precision", justify="right", no_wrap=True)
        table.add_column("F1", justify="right", no_wrap=True)
        table.add_column("Recalled/Stmts", justify="right", no_wrap=True)
        table.add_column("Relevant/Cites", justify="right", no_wrap=True)
        table.add_row(
            Text("Qian (2024) Lenient"),
            format_score(qian.get("recall"), digits=4),
            format_score(qian.get("precision"), digits=4),
            format_score(qian.get("f1"), digits=4),
            Text(
                f"{qian.get('recalled_statements', 0)}/{qian.get('checkable_statements', 0)} "
                f"(excl={qian.get('excluded_statements', 0)})",
                style="dim",
            ),
            Text(
                f"{qian.get('relevant_citations', 0)}/{qian.get('total_citations', 0)}",
                style="dim",
            ),
        )
        table.add_row(
            Text("ALCE (2023) Strict"),
            format_score(alce.get("recall"), digits=4),
            format_score(alce.get("precision"), digits=4),
            format_score(alce.get("f1"), digits=4),
            Text(
                f"{alce.get('recalled_statements', 0)}/{alce.get('total_statements', 0)}",
                style="dim",
            ),
            Text(
                f"{alce.get('relevant_citations', 0)}/{alce.get('total_citations', 0)}",
                style="dim",
            ),
        )
        out.print()
        out.print(table)

    detail = Text()
    detail.append("Citations  ", style="bold dim")
    detail.append("validity=")
    detail.append_text(format_score(validity.get("rate"), digits=4))
    detail.append(
        f" ({validity.get('valid_markers', 0)}/{validity.get('total_markers', 0)} valid, "
        f"{validity.get('invalid_markers', 0)} invalid)",
        style="dim",
    )
    if stmt_v.get("total"):
        detail.append(
            f"  |  stmts: sup={stmt_v.get('supported', 0)} "
            f"unsup={stmt_v.get('unsupported', 0)} "
            f"contra={stmt_v.get('contradicted', 0)}",
            style="dim",
        )
    if pair_v.get("total"):
        detail.append(
            f"  |  pairs: sup={pair_v.get('supported', 0)} "
            f"unsup={pair_v.get('unsupported', 0)} "
            f"contra={pair_v.get('contradicted', 0)}",
            style="dim",
        )
    out.print(detail)


def _render_failures_table(
    out: Console,
    rows: Sequence[tuple[str, str, str]],
    *,
    id_header: str,
) -> None:
    table = Table(
        title=f"Failures ({len(rows)})",
        title_justify="left",
        box=box.SIMPLE_HEAD,
        header_style="bold",
        pad_edge=False,
    )
    table.add_column(id_header, style="bold red", no_wrap=True)
    table.add_column("Metric / Stage", style="yellow", no_wrap=True)
    table.add_column("Reason")
    for target, stage, reason in rows[:_MAX_FAILURE_ROWS]:
        table.add_row(Text(target), Text(stage), Text(_truncate(reason, 90)))
    out.print(table)
    overflow = len(rows) - _MAX_FAILURE_ROWS
    if overflow > 0:
        out.print(Text(f"  ... and {overflow} more failure(s) in the JSON report.", style="dim"))


def _lowest_single_turn_samples(
    samples: Sequence[Mapping[str, Any]],
) -> list[tuple[str, float, dict[str, float], str]]:
    ranked: list[tuple[float, str, dict[str, float], str]] = []
    for sample in samples:
        scores = sample.get("scores") or {}
        if not scores:
            continue
        avg = sum(scores.values()) / len(scores)
        if avg < 1.0:
            ranked.append(
                (avg, str(sample["id"]), dict(scores), str(sample.get("user_input") or ""))
            )
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [
        (sid, avg, scores, question) for avg, sid, scores, question in ranked[:_MAX_LOWEST_ROWS]
    ]


def _lowest_multiturn_turns(
    conversations: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str, float, dict[str, float], str]]:
    ranked: list[tuple[float, str, int, str, dict[str, float], str]] = []
    for conv in conversations:
        conv_id = str(conv["id"])
        for turn in conv.get("turns") or []:
            scores = turn.get("scores") or {}
            if not scores:
                continue
            avg = sum(scores.values()) / len(scores)
            if avg < 1.0:
                turn_idx = int(turn["turn_index"])
                turn_type = str((turn.get("metadata") or {}).get("turn_type") or "-")
                ranked.append(
                    (
                        avg,
                        conv_id,
                        turn_idx,
                        turn_type,
                        dict(scores),
                        str(turn.get("user_input") or ""),
                    )
                )
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    return [
        (f"{conv_id}#t{turn_idx}", turn_type, avg, scores, question)
        for avg, conv_id, turn_idx, turn_type, scores, question in ranked[:_MAX_LOWEST_ROWS]
    ]


def _lowest_multiturn_conversations(
    conversations: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str, float, dict[str, float]]]:
    ranked: list[tuple[float, str, str, dict[str, float]]] = []
    for conv in conversations:
        scores = conv.get("scores") or {}
        if not scores:
            continue
        avg = sum(scores.values()) / len(scores)
        if avg < 1.0:
            category = str((conv.get("metadata") or {}).get("category") or "-")
            ranked.append((avg, str(conv["id"]), category, dict(scores)))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [(cid, cat, avg, scores) for avg, cid, cat, scores in ranked[:_MAX_LOWEST_ROWS]]


def _render_usage_and_artifacts(
    out: Console,
    usage: Mapping[str, Any],
    artifacts: Mapping[str, Path | str],
    *,
    resume_command: str | None = None,
) -> None:
    req = int(usage.get("request_count") or 0)
    chat = int(usage.get("chat_requests") or 0)
    emb = int(usage.get("embedding_requests") or 0)
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    total = int(usage.get("total_tokens") or 0)
    cost = float(usage.get("cost_usd") or 0.0)

    usage_text = Text()
    usage_text.append("Usage      ", style="bold dim")
    usage_text.append(
        f"{req} reqs (chat={chat}, emb={emb})  |  "
        f"{total:,} tokens (in={prompt:,}, out={completion:,})  |  "
    )
    usage_text.append(f"${cost:.4f}", style="bold cyan" if cost > 0 else "dim")
    out.print()
    out.print(usage_text)

    if artifacts:
        _render_artifacts_table(out, artifacts)

    if resume_command:
        out.print()
        out.print(Text("Resume with:", style="bold yellow"))
        out.print(Text(f"  {resume_command}", style="bold"), soft_wrap=True)


def _render_artifacts_table(
    out: Console,
    artifacts: Mapping[str, Path | str],
    *,
    title: str = "Artifacts",
) -> None:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold dim", no_wrap=True)
    grid.add_column()
    for kind, path in artifacts.items():
        grid.add_row(str(kind), Text(str(path)))
    out.print()
    out.print(Text(title, style="bold"))
    out.print(grid)


def _build_resume_command(
    *,
    subcommand: str,
    report: Mapping[str, Any],
    fixture_path: Path | None,
) -> str | None:
    run = report["run"]
    status = str(run.get("status", "completed"))
    checkpoint = (report.get("artifacts") or {}).get("checkpoint")
    if status == "completed" or not checkpoint:
        return None
    fixture_flag = f" --fixture {fixture_path}" if fixture_path else ""
    return (
        f"uv run ragas-eval {subcommand} --dataset {run['dataset']['path']} "
        f"--mode {run['mode']}{fixture_flag} --resume {checkpoint}"
    )
