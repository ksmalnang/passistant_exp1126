"""Citation quality evaluation (Qian et al. arXiv:2410.11217v1, ALCE, AttrScore, validity)."""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from src.eval.openrouter import (
    InsufficientCreditsError,
    OpenRouterClient,
    ragas_extra_body,
)

logger = logging.getLogger(__name__)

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
MAX_SUBSET_SEARCH_CITATIONS = 5

Verdict = Literal["supported", "unsupported", "contradicted"]

_SOURCES_SECTION_RE = re.compile(
    r"\n\s*(?:Sources|Sumber|References|Daftar Pustaka|Referensi)\s*:.*$",
    re.IGNORECASE | re.DOTALL,
)
_CITATION_BRACKET_RE = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\](?!\()")
_EMPHASIS_RE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__|`([^`]+)`")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$")
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-{2,}:?\s*\|)+\s*$")
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_SENTENCE_END_RE = re.compile(
    r"(?P<punct>[.!?])(?P<close>[\"'”’*_)\]]*)(?P<trail>(?:\s*\[\s*\d+(?:\s*,\s*\d+)*\s*\](?!\()))*\s+(?=[A-Z0-9\"'“‘(\[*_])"
)
_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "no",
        "hlm",
        "hal",
        "dr",
        "prof",
        "ir",
        "drs",
        "dra",
        "s.t",
        "m.t",
        "s.kom",
        "m.kom",
        "s.pd",
        "m.pd",
        "s.si",
        "m.si",
        "s.e",
        "m.m",
        "ph.d",
        "s.d",
        "dll",
        "dst",
        "dkk",
        "dsb",
        "a.n",
        "u.p",
        "yth",
        "rp",
        "tgl",
        "thn",
        "jl",
        "jln",
        "kab",
        "kec",
        "kel",
        "prov",
        "fig",
        "tab",
        "vs",
        "e.g",
        "i.e",
        "etc",
    }
)
_VERDICT_MAP: dict[str, Verdict] = {
    "supported": "supported",
    "entailed": "supported",
    "entailment": "supported",
    "unsupported": "unsupported",
    "neutral": "unsupported",
    "not_supported": "unsupported",
    "contradicted": "contradicted",
    "contradiction": "contradicted",
}


@dataclass(frozen=True)
class StatementSpan:
    """One segmented statement extracted from an assistant response."""

    index: int
    text: str
    raw_text: str
    citation_ids: tuple[int, ...]


@dataclass(frozen=True)
class ValidityEvaluation:
    """Deterministic structural validity result for inline citation markers."""

    score: float | None
    skip_reason: str | None
    total_markers: int
    valid_markers: int
    invalid_markers: tuple[int, ...]
    context_count: int
    empty_context_clean: bool = False
    empty_context_hallucinated: bool = False


@dataclass(frozen=True)
class EntailmentRequest:
    """One premise-hypothesis verification item in a judge batch."""

    check_id: str
    passage_ids: tuple[int, ...]
    statement: str


@dataclass(frozen=True)
class EntailmentJudgment:
    """Three-way AttrScore entailment judgment for one check."""

    verdict: Verdict
    reason: str = ""

    @property
    def entails(self) -> bool:
        return self.verdict == "supported"


class EntailmentVerifier(Protocol):
    """Protocol for batched entailment verification over numbered passages."""

    async def verify_batch(
        self,
        contexts: Sequence[str],
        requests: Sequence[EntailmentRequest],
    ) -> dict[str, EntailmentJudgment]: ...


@dataclass(frozen=True)
class CitationEvaluationOutcome:
    """Per-sample/per-turn citation scores, skip reasons, failures, and audit trace."""

    scores: dict[str, float]
    skipped: dict[str, str]
    failures: dict[str, str]
    audit: dict[str, Any]


def extract_citation_ids(text: str) -> list[int]:
    """Return every inline numeric citation ID in appearance order."""
    body = _SOURCES_SECTION_RE.sub("", text)
    ids: list[int] = []
    for match in _CITATION_BRACKET_RE.finditer(body):
        for part in match.group(1).split(","):
            stripped = part.strip()
            if stripped:
                ids.append(int(stripped))
    return ids


def score_citation_validity(
    response: str,
    retrieved_contexts: Sequence[str],
    *,
    answerable: bool | None = None,
) -> ValidityEvaluation:
    """Check whether inline citation markers stay within 1..len(retrieved_contexts)."""
    markers = extract_citation_ids(response)
    context_count = len(retrieved_contexts)
    valid = [cid for cid in markers if 1 <= cid <= context_count]
    invalid = tuple(cid for cid in markers if cid < 1 or cid > context_count)

    if context_count == 0:
        if not markers:
            return ValidityEvaluation(
                score=1.0,
                skip_reason=None,
                total_markers=0,
                valid_markers=0,
                invalid_markers=(),
                context_count=0,
                empty_context_clean=True,
            )
        return ValidityEvaluation(
            score=0.0,
            skip_reason=None,
            total_markers=len(markers),
            valid_markers=0,
            invalid_markers=invalid,
            context_count=0,
            empty_context_hallucinated=True,
        )

    if not markers:
        if answerable is False:
            return ValidityEvaluation(
                score=1.0,
                skip_reason=None,
                total_markers=0,
                valid_markers=0,
                invalid_markers=(),
                context_count=context_count,
            )
        return ValidityEvaluation(
            score=None,
            skip_reason="No citations in response",
            total_markers=0,
            valid_markers=0,
            invalid_markers=(),
            context_count=context_count,
        )

    return ValidityEvaluation(
        score=round(len(valid) / len(markers), 4),
        skip_reason=None,
        total_markers=len(markers),
        valid_markers=len(valid),
        invalid_markers=invalid,
        context_count=context_count,
    )


def segment_response_statements(response: str) -> list[StatementSpan]:
    """Segment a Markdown Indonesian response into statement units with bound citation IDs."""
    body = _SOURCES_SECTION_RE.sub("", response).replace("\r\n", "\n").strip()
    if not body:
        return []

    blocks = _parse_markdown_blocks(body)
    raw_segments: list[str] = []
    idx = 0
    while idx < len(blocks):
        kind, lines = blocks[idx]
        if kind == "heading":
            heading_text = _HEADING_RE.sub(r"\1", lines[0]).strip()
            if extract_citation_ids(heading_text):
                raw_segments.append(heading_text)
            idx += 1
            continue

        if kind == "prose":
            prose_text = " ".join(line.strip() for line in lines)
            next_kind = blocks[idx + 1][0] if idx + 1 < len(blocks) else None
            if next_kind in {"list", "table"} and prose_text.rstrip().endswith(":"):
                sentences = _split_indonesian_sentences(prose_text)
                if len(sentences) > 1:
                    raw_segments.extend(sentences[:-1])
                    intro = sentences[-1]
                else:
                    intro = prose_text
                next_lines = blocks[idx + 1][1]
                idx += 2
                trailing_cites = ""
                if idx < len(blocks) and blocks[idx][0] == "prose":
                    maybe_cite = " ".join(line.strip() for line in blocks[idx][1])
                    if _is_citation_only(maybe_cite):
                        trailing_cites = maybe_cite
                        idx += 1
                if next_kind == "list":
                    raw_segments.extend(_segment_list_block(next_lines, intro, trailing_cites))
                else:
                    raw_segments.extend(_segment_table_block(next_lines, intro, trailing_cites))
                continue
            raw_segments.extend(_split_indonesian_sentences(prose_text))
            idx += 1
            continue

        trailing_cites = ""
        if idx + 1 < len(blocks) and blocks[idx + 1][0] == "prose":
            maybe_cite = " ".join(line.strip() for line in blocks[idx + 1][1])
            if _is_citation_only(maybe_cite):
                trailing_cites = maybe_cite
                idx += 1
        if kind == "list":
            raw_segments.extend(_segment_list_block(lines, "", trailing_cites))
        else:
            raw_segments.extend(_segment_table_block(lines, "", trailing_cites))
        idx += 1

    spans: list[StatementSpan] = []
    for segment in raw_segments:
        cleaned = _clean_statement_text(segment)
        if not cleaned:
            continue
        dedup_ids = tuple(dict.fromkeys(extract_citation_ids(segment)))
        spans.append(
            StatementSpan(
                index=len(spans) + 1,
                text=cleaned,
                raw_text=segment.strip(),
                citation_ids=dedup_ids,
            )
        )
    return spans


def _parse_markdown_blocks(body: str) -> list[tuple[str, list[str]]]:
    blocks: list[tuple[str, list[str]]] = []
    lines = body.split("\n")
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if not line.strip():
            idx += 1
            continue
        if _HEADING_RE.match(line):
            blocks.append(("heading", [line]))
            idx += 1
            continue
        if _TABLE_ROW_RE.match(line):
            table_lines: list[str] = []
            while idx < len(lines) and _TABLE_ROW_RE.match(lines[idx]):
                table_lines.append(lines[idx])
                idx += 1
            blocks.append(("table", table_lines))
            continue
        if _LIST_ITEM_RE.match(line):
            list_lines: list[str] = []
            while idx < len(lines):
                curr = lines[idx]
                if not curr.strip():
                    break
                if _LIST_ITEM_RE.match(curr) or (list_lines and curr.startswith(("  ", "\t"))):
                    list_lines.append(curr)
                    idx += 1
                else:
                    break
            blocks.append(("list", list_lines))
            continue
        prose_lines: list[str] = []
        while idx < len(lines):
            curr = lines[idx]
            if (
                not curr.strip()
                or _HEADING_RE.match(curr)
                or _TABLE_ROW_RE.match(curr)
                or _LIST_ITEM_RE.match(curr)
            ):
                break
            prose_lines.append(curr)
            idx += 1
        blocks.append(("prose", prose_lines))
    return blocks


def _segment_list_block(lines: list[str], intro: str, trailing_cites: str) -> list[str]:
    items: list[str] = []
    for line in lines:
        match = _LIST_ITEM_RE.match(line)
        if match:
            items.append(match.group(1).strip())
        elif items:
            items[-1] = f"{items[-1]} {line.strip()}".strip()
    if not items:
        return [intro] if intro else []

    item_cites = [bool(extract_citation_ids(item)) for item in items]
    has_earlier_cites = any(item_cites[:-1])
    any_item_cites = any(item_cites)
    intro_has_cites = bool(extract_citation_ids(intro))
    has_trailing = bool(trailing_cites)

    # Group list as a single statement when only the block boundary carries a citation
    # (PASsistant's "avoid unnecessary citation repetition" pattern) or for uncited phrase lists.
    all_phrase_items = all(not _ends_with_sentence_punct(item) for item in items)
    group_as_one = (
        has_trailing
        or (not has_earlier_cites and (item_cites[-1] or intro_has_cites))
        or (not any_item_cites and not intro_has_cites and all_phrase_items)
    )
    if group_as_one:
        joined = "; ".join(items)
        combined = f"{intro} {joined}".strip() if intro else joined
        if trailing_cites:
            combined = f"{combined} {trailing_cites}".strip()
        return [combined]

    prefix = f"{intro} " if intro else ""
    return [f"{prefix}{item}".strip() for item in items]


def _segment_table_block(lines: list[str], intro: str, trailing_cites: str) -> list[str]:
    data_lines = [line for line in lines if not _TABLE_SEP_RE.match(line)]
    if not data_lines:
        return [intro] if intro else []

    rows = [_split_table_cells(line) for line in data_lines]
    if len(rows) >= 2 and any(_TABLE_SEP_RE.match(line) for line in lines):
        headers = rows[0]
        body_rows = rows[1:]
        formatted_rows = [_format_table_row(headers, row) for row in body_rows]
    else:
        formatted_rows = ["; ".join(cell for cell in row if cell) for row in rows]
    formatted_rows = [row for row in formatted_rows if row]
    if not formatted_rows:
        return [intro] if intro else []

    row_cites = [bool(extract_citation_ids(row)) for row in formatted_rows]
    has_earlier_cites = any(row_cites[:-1])
    if has_earlier_cites and not trailing_cites:
        prefix = f"{intro} " if intro else ""
        return [f"{prefix}{row}".strip() for row in formatted_rows]

    joined = " | ".join(formatted_rows)
    combined = f"{intro} {joined}".strip() if intro else joined
    if trailing_cites:
        combined = f"{combined} {trailing_cites}".strip()
    return [combined]


def _split_table_cells(line: str) -> list[str]:
    stripped = line.strip().strip("|")
    return [cell.strip() for cell in stripped.split("|")]


def _format_table_row(headers: list[str], row: list[str]) -> str:
    parts: list[str] = []
    for idx, cell in enumerate(row):
        if not cell:
            continue
        header = headers[idx].strip() if idx < len(headers) else ""
        parts.append(f"{header}: {cell}" if header else cell)
    return "; ".join(parts)


def _split_indonesian_sentences(text: str) -> list[str]:
    compact = " ".join(text.split())
    if not compact:
        return []

    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(compact):
        punct = match.group("punct")
        punct_pos = match.start("punct")
        if punct == "." and _is_protected_period(compact, punct_pos):
            continue
        end_pos = (
            match.end("trail")
            if match.group("trail")
            else (match.end("close") if match.group("close") else match.end("punct"))
        )
        segment = compact[start:end_pos].strip()
        if segment:
            sentences.append(segment)
        start = match.end()

    tail = compact[start:].strip()
    if tail:
        if sentences and _is_citation_only(tail):
            sentences[-1] = f"{sentences[-1]} {tail}"
        else:
            sentences.append(tail)
    return sentences


def _is_protected_period(text: str, dot_pos: int) -> bool:
    before = text[:dot_pos]
    token_match = re.search(r"([A-Za-z0-9.]+)$", before)
    if not token_match:
        return False
    raw_token = token_match.group(1)
    token = raw_token.lower()
    if token in _ABBREVIATIONS:
        return True
    prefix = before[: token_match.start()].strip()
    # Lowercase single-letter list label at start (e.g. "a. Cuti...") or initial before a name.
    if len(raw_token) == 1 and raw_token.islower() and not prefix:
        return True
    # Bare integer list label right at the start of prose (e.g. "1. Syarat...").
    return raw_token.isdigit() and not prefix


def _ends_with_sentence_punct(text: str) -> bool:
    without_cites = _CITATION_BRACKET_RE.sub("", text).strip()
    return bool(without_cites) and without_cites[-1] in ".!?"


def _is_citation_only(text: str) -> bool:
    stripped = _CITATION_BRACKET_RE.sub("", text).strip(" .,;:")
    return bool(extract_citation_ids(text)) and not stripped


def _clean_statement_text(segment: str) -> str:
    without_cites = _CITATION_BRACKET_RE.sub("", segment)
    without_emphasis = _EMPHASIS_RE.sub(
        lambda m: m.group(1) or m.group(2) or m.group(3) or "", without_cites
    )
    cleaned = re.sub(r"\s+([.,;:?!])", r"\1", without_emphasis)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned if any(ch.isalnum() for ch in cleaned) else ""


class OpenRouterCitationVerifier:
    """Batched structured-JSON entailment judge running on OpenRouterClient."""

    def __init__(
        self,
        client: OpenRouterClient,
        model: str,
        *,
        extra_body: dict[str, Any] | None = None,
        max_retries: int = 3,
    ):
        self.client = client
        self.model = model
        self.extra_body = extra_body if extra_body is not None else ragas_extra_body("llm")
        self.max_retries = max_retries

    async def verify_batch(
        self,
        contexts: Sequence[str],
        requests: Sequence[EntailmentRequest],
    ) -> dict[str, EntailmentJudgment]:
        if not requests:
            return {}
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._verify_sync, list(contexts), list(requests))

    def _verify_sync(
        self,
        contexts: list[str],
        requests: list[EntailmentRequest],
    ) -> dict[str, EntailmentJudgment]:
        messages = _build_judge_messages(contexts, requests)
        expected_ids = {req.check_id for req in requests}
        last_error = ""
        for attempt in range(1, self.max_retries + 1):
            try:
                raw = self.client.chat(
                    model=self.model,
                    messages=messages,
                    temperature=0.0,
                    json_mode=True,
                    extra_body=self.extra_body,
                )
            except (InsufficientCreditsError, InterruptedError):
                raise
            parsed, error = _parse_judge_response(raw, expected_ids)
            if parsed is not None:
                return parsed
            last_error = error
            logger.warning(
                "Citation judge returned invalid JSON (attempt %d/%d): %s",
                attempt,
                self.max_retries,
                error,
            )
        raise RuntimeError(f"Citation judge failed after {self.max_retries} attempts: {last_error}")


def _build_judge_messages(
    contexts: Sequence[str],
    requests: Sequence[EntailmentRequest],
) -> list[dict[str, str]]:
    passages_block = "\n\n".join(f"[{idx}] {text}" for idx, text in enumerate(contexts, start=1))
    checks_payload = [
        {
            "id": req.check_id,
            "passage_ids": list(req.passage_ids),
            "statement": req.statement,
        }
        for req in requests
    ]
    system_prompt = (
        "You are a strict citation entailment judge for an Indonesian academic RAG system.\n"
        "For each check, evaluate whether the STATEMENT is entailed SOLELY by the concatenated "
        "PASSAGES listed in `passage_ids` (never use outside knowledge or unlisted passages).\n"
        "Classify each check into exactly one verdict:\n"
        '- "supported": every factual claim, condition, entity, code, and number in the statement '
        "is directly stated in or strictly entailed by the specified passage(s) "
        "(valid Indonesian paraphrases and faithfully read table rows count as supported).\n"
        '- "contradicted": the specified passage(s) directly contradict a factual claim, number, '
        "rule, condition, or entity in the statement.\n"
        '- "unsupported": the specified passage(s) do not contain enough evidence to verify the '
        "statement (missing facts, unstated extra details, or unrelated passages).\n"
        "Return ONLY valid JSON matching:\n"
        '{"checks": [{"id": "<check_id>", "verdict": "supported|unsupported|contradicted", '
        '"reason": "<brief <=15 word explanation>"}]}\n'
        "Include every requested check id exactly once."
    )
    user_prompt = (
        f"PASSAGES:\n{passages_block}\n\n"
        f"CHECKS:\n{json.dumps(checks_payload, ensure_ascii=False, indent=2)}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _parse_judge_response(
    raw: str,
    expected_ids: set[str],
) -> tuple[dict[str, EntailmentJudgment] | None, str]:
    cleaned = _FENCE_RE.sub("", raw.strip())
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, f"JSON decode error: {exc.msg}"

    if isinstance(payload, dict) and isinstance(payload.get("checks"), list):
        items = payload["checks"]
    elif isinstance(payload, list):
        items = payload
    else:
        return None, "Expected JSON object with 'checks' list"

    judgments: dict[str, EntailmentJudgment] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        check_id = str(item.get("id") or "").strip()
        if check_id not in expected_ids:
            continue
        raw_verdict = str(item.get("verdict") or "").strip().lower()
        verdict = _VERDICT_MAP.get(raw_verdict)
        if verdict is None:
            return None, f"Unknown verdict {raw_verdict!r} for {check_id}"
        judgments[check_id] = EntailmentJudgment(
            verdict=verdict,
            reason=str(item.get("reason") or "").strip(),
        )

    missing = sorted(expected_ids - set(judgments))
    if missing:
        return None, f"Missing check ids: {', '.join(missing[:5])}"
    return judgments, ""


async def evaluate_response_citations(
    response: str,
    retrieved_contexts: Sequence[str],
    verifier: EntailmentVerifier | None,
    *,
    answerable: bool | None = None,
    compute_entailment: bool = True,
    max_subset_citations: int = MAX_SUBSET_SEARCH_CITATIONS,
) -> CitationEvaluationOutcome:
    """Evaluate validity plus Qian et al. (2024) and ALCE citation recall/precision/F1."""
    validity = score_citation_validity(response, retrieved_contexts, answerable=answerable)
    scores: dict[str, float] = {}
    skipped: dict[str, str] = {}
    failures: dict[str, str] = {}

    if validity.score is not None:
        scores[CITATION_VALIDITY_METRIC] = validity.score
    elif validity.skip_reason is not None:
        skipped[CITATION_VALIDITY_METRIC] = validity.skip_reason

    statements = segment_response_statements(response)
    context_count = len(retrieved_contexts)
    validity_audit = {
        "score": validity.score,
        "total_markers": validity.total_markers,
        "valid_markers": validity.valid_markers,
        "invalid_markers": list(validity.invalid_markers),
        "context_count": context_count,
        "empty_context_clean": validity.empty_context_clean,
        "empty_context_hallucinated": validity.empty_context_hallucinated,
    }

    if not compute_entailment:
        return CitationEvaluationOutcome(
            scores=scores,
            skipped=skipped,
            failures=failures,
            audit={"validity": validity_audit, "entailment_evaluated": False},
        )

    if context_count == 0:
        reason = (
            "No retrieved contexts on unanswerable turn"
            if answerable is False
            else "No retrieved contexts"
        )
        for metric in CITATION_ENTAILMENT_METRIC_NAMES:
            skipped[metric] = reason
        return CitationEvaluationOutcome(
            scores=scores,
            skipped=skipped,
            failures=failures,
            audit={"validity": validity_audit, "entailment_evaluated": False},
        )

    if not response.strip():
        for metric in CITATION_ENTAILMENT_METRIC_NAMES:
            failures[metric] = "Empty response"
        return CitationEvaluationOutcome(
            scores=scores,
            skipped=skipped,
            failures=failures,
            audit={"validity": validity_audit, "entailment_evaluated": False},
        )

    if not statements:
        for metric in CITATION_ENTAILMENT_METRIC_NAMES:
            skipped[metric] = "No evaluable statements"
        return CitationEvaluationOutcome(
            scores=scores,
            skipped=skipped,
            failures=failures,
            audit={"validity": validity_audit, "entailment_evaluated": False},
        )

    if verifier is None:
        raise ValueError("Entailment verifier is required when compute_entailment=True")

    stmt_valid: dict[int, tuple[int, ...]] = {}
    stmt_invalid: dict[int, tuple[int, ...]] = {}
    for stmt in statements:
        stmt_valid[stmt.index] = tuple(
            cid for cid in stmt.citation_ids if 1 <= cid <= context_count
        )
        stmt_invalid[stmt.index] = tuple(
            cid for cid in stmt.citation_ids if cid < 1 or cid > context_count
        )

    cache: dict[tuple[int, tuple[int, ...]], EntailmentJudgment] = {}
    all_passage_ids = tuple(range(1, context_count + 1))

    # Round 1: full cited sets, individual passages when |C_i| >= 2, and C_all for uncited statements.
    round1_keys: list[tuple[int, tuple[int, ...], str]] = []
    for stmt in statements:
        valid_ids = stmt_valid[stmt.index]
        invalid_ids = stmt_invalid[stmt.index]
        if valid_ids:
            sorted_valid = tuple(sorted(valid_ids))
            round1_keys.append((stmt.index, sorted_valid, stmt.text))
            if len(valid_ids) >= 2:
                for cid in valid_ids:
                    round1_keys.append((stmt.index, (cid,), stmt.text))
        elif not invalid_ids:
            round1_keys.append((stmt.index, all_passage_ids, stmt.text))

    await _run_cached_batch(verifier, retrieved_contexts, round1_keys, cache)

    # Round 2 (lazy): leave-one-out checks only when |C_i| >= 3 and individual c_ij does not entail.
    round2_keys: list[tuple[int, tuple[int, ...], str]] = []
    for stmt in statements:
        valid_ids = stmt_valid[stmt.index]
        if len(valid_ids) < 3:
            continue
        sorted_valid = tuple(sorted(valid_ids))
        if not cache[(stmt.index, sorted_valid)].entails:
            continue
        for cid in valid_ids:
            if not cache[(stmt.index, (cid,))].entails:
                loo = tuple(sorted(other for other in valid_ids if other != cid))
                round2_keys.append((stmt.index, loo, stmt.text))

    await _run_cached_batch(verifier, retrieved_contexts, round2_keys, cache)

    # Round 3 (ultra-lazy): Qian Eq. (1)(b) subset witness search for duplicate/redundant citations.
    await _resolve_qian_subset_witnesses(
        verifier,
        retrieved_contexts,
        statements,
        stmt_valid,
        cache,
        max_subset_citations=max_subset_citations,
    )

    return _assemble_entailment_outcome(
        statements=statements,
        stmt_valid=stmt_valid,
        stmt_invalid=stmt_invalid,
        all_passage_ids=all_passage_ids,
        cache=cache,
        validity_audit=validity_audit,
        scores=scores,
        skipped=skipped,
        failures=failures,
        max_subset_citations=max_subset_citations,
    )


async def _run_cached_batch(
    verifier: EntailmentVerifier,
    contexts: Sequence[str],
    entries: Sequence[tuple[int, tuple[int, ...], str]],
    cache: dict[tuple[int, tuple[int, ...]], EntailmentJudgment],
) -> None:
    pending_keys: list[tuple[int, tuple[int, ...]]] = []
    requests: list[EntailmentRequest] = []
    seen: set[tuple[int, tuple[int, ...]]] = set()
    for stmt_idx, passage_ids, text in entries:
        key = (stmt_idx, passage_ids)
        if key in cache or key in seen:
            continue
        seen.add(key)
        check_id = f"s{stmt_idx}_p{'-'.join(str(p) for p in passage_ids)}"
        pending_keys.append(key)
        requests.append(
            EntailmentRequest(check_id=check_id, passage_ids=passage_ids, statement=text)
        )
    if not requests:
        return
    judgments = await verifier.verify_batch(contexts, requests)
    for key, req in zip(pending_keys, requests, strict=True):
        cache[key] = judgments[req.check_id]


async def _resolve_qian_subset_witnesses(
    verifier: EntailmentVerifier,
    contexts: Sequence[str],
    statements: Sequence[StatementSpan],
    stmt_valid: dict[int, tuple[int, ...]],
    cache: dict[tuple[int, tuple[int, ...]], EntailmentJudgment],
    *,
    max_subset_citations: int,
) -> None:
    candidates: list[tuple[StatementSpan, int, list[int]]] = []
    for stmt in statements:
        valid_ids = stmt_valid[stmt.index]
        if len(valid_ids) < 3 or len(valid_ids) > max_subset_citations:
            continue
        sorted_valid = tuple(sorted(valid_ids))
        full_entails = cache[(stmt.index, sorted_valid)].entails
        unsupported = [cid for cid in valid_ids if not cache[(stmt.index, (cid,))].entails]
        if len(unsupported) < 2:
            continue
        for cid in unsupported:
            loo = tuple(sorted(other for other in valid_ids if other != cid))
            loo_judgment = cache.get((stmt.index, loo))
            # If removing cid breaks full entailment, C_i \ {cid} is already a valid Qian witness.
            if full_entails and loo_judgment is not None and not loo_judgment.entails:
                continue
            others = [other for other in unsupported if other != cid]
            if others:
                candidates.append((stmt, cid, others))

    if not candidates:
        return

    unresolved = list(candidates)
    max_size = max(len(others) for _, _, others in unresolved)
    for subset_size in range(1, max_size + 1):
        batch_entries: list[tuple[int, tuple[int, ...], str]] = []
        for stmt, cid, others in unresolved:
            if len(others) < subset_size:
                continue
            for subset in itertools.combinations(others, subset_size):
                sorted_sub = tuple(sorted(subset))
                with_cid = tuple(sorted((*subset, cid)))
                if subset_size > 1:
                    batch_entries.append((stmt.index, sorted_sub, stmt.text))
                batch_entries.append((stmt.index, with_cid, stmt.text))
        await _run_cached_batch(verifier, contexts, batch_entries, cache)

        next_unresolved: list[tuple[StatementSpan, int, list[int]]] = []
        for stmt, cid, others in unresolved:
            if not _has_qian_subset_witness(stmt.index, cid, others, cache, subset_size):
                next_unresolved.append((stmt, cid, others))
        unresolved = next_unresolved
        if not unresolved:
            break


def _has_qian_subset_witness(
    stmt_idx: int,
    cid: int,
    others: Sequence[int],
    cache: dict[tuple[int, tuple[int, ...]], EntailmentJudgment],
    max_size: int,
) -> bool:
    for size in range(1, min(max_size, len(others)) + 1):
        for subset in itertools.combinations(others, size):
            sorted_sub = tuple(sorted(subset))
            with_cid = tuple(sorted((*subset, cid)))
            sub_judgment = cache.get((stmt_idx, sorted_sub))
            with_judgment = cache.get((stmt_idx, with_cid))
            if (
                sub_judgment is not None
                and not sub_judgment.entails
                and with_judgment is not None
                and with_judgment.entails
            ):
                return True
    return False


def _assemble_entailment_outcome(
    *,
    statements: Sequence[StatementSpan],
    stmt_valid: dict[int, tuple[int, ...]],
    stmt_invalid: dict[int, tuple[int, ...]],
    all_passage_ids: tuple[int, ...],
    cache: dict[tuple[int, tuple[int, ...]], EntailmentJudgment],
    validity_audit: dict[str, Any],
    scores: dict[str, float],
    skipped: dict[str, str],
    failures: dict[str, str],
    max_subset_citations: int,
) -> CitationEvaluationOutcome:
    alce_recalled = 0
    qian_recalled = 0
    qian_checkable = 0
    qian_excluded = 0
    alce_relevant_cits = 0
    qian_relevant_cits = 0
    total_cits = 0

    stmt_verdicts = {"supported": 0, "unsupported": 0, "contradicted": 0}
    pair_verdicts = {"supported": 0, "unsupported": 0, "contradicted": 0}
    statement_audits: list[dict[str, Any]] = []

    for stmt in statements:
        valid_ids = stmt_valid[stmt.index]
        invalid_ids = stmt_invalid[stmt.index]
        sorted_valid = tuple(sorted(valid_ids))

        full_judgment: EntailmentJudgment | None = None
        c_all_judgment: EntailmentJudgment | None = None
        excluded_qian = False

        if valid_ids:
            full_judgment = cache[(stmt.index, sorted_valid)]
            stmt_verdicts[full_judgment.verdict] += 1
            recalled = 1 if full_judgment.entails else 0
            alce_recalled += recalled
            qian_recalled += recalled
            qian_checkable += 1
        elif invalid_ids:
            recalled = 0
            qian_checkable += 1
        else:
            c_all_judgment = cache[(stmt.index, all_passage_ids)]
            recalled = 0
            if not c_all_judgment.entails:
                excluded_qian = True
                qian_excluded += 1
            else:
                qian_checkable += 1

        full_entails = bool(full_judgment and full_judgment.entails)
        unsupported_valid = [cid for cid in valid_ids if not cache[(stmt.index, (cid,))].entails]
        citation_audits: list[dict[str, Any]] = []

        for cid in stmt.citation_ids:
            total_cits += 1
            if cid in invalid_ids:
                citation_audits.append(
                    {
                        "id": cid,
                        "valid_id": False,
                        "verdict": "unsupported",
                        "reason": "Citation ID out of range",
                        "relevant_alce": 0,
                        "relevant_qian": 0,
                    }
                )
                continue

            indiv = cache[(stmt.index, (cid,))]
            pair_verdicts[indiv.verdict] += 1

            # ALCE Strict Precision (Gao et al., 2023).
            if not full_entails:
                rel_alce = 0
            elif len(valid_ids) == 1 or indiv.entails:
                rel_alce = 1
            else:
                loo = tuple(sorted(other for other in valid_ids if other != cid))
                loo_entails = cache[(stmt.index, loo)].entails
                rel_alce = 0 if loo_entails else 1

            # Qian Comprehensive Precision (arXiv:2410.11217v1 Eq. 1).
            if indiv.entails:
                rel_qian = 1
            elif len(valid_ids) == 1:
                rel_qian = 0
            else:
                loo = tuple(sorted(other for other in valid_ids if other != cid))
                loo_judgment = cache.get((stmt.index, loo))
                if full_entails and loo_judgment is not None and not loo_judgment.entails:
                    rel_qian = 1
                elif len(valid_ids) <= max_subset_citations:
                    others = [other for other in unsupported_valid if other != cid]
                    rel_qian = (
                        1
                        if _has_qian_subset_witness(stmt.index, cid, others, cache, len(others))
                        else 0
                    )
                else:
                    rel_qian = 0

            alce_relevant_cits += rel_alce
            qian_relevant_cits += rel_qian
            citation_audits.append(
                {
                    "id": cid,
                    "valid_id": True,
                    "verdict": indiv.verdict,
                    "reason": indiv.reason,
                    "relevant_alce": rel_alce,
                    "relevant_qian": rel_qian,
                }
            )

        statement_audits.append(
            {
                "index": stmt.index,
                "text": stmt.text,
                "cited_ids": list(stmt.citation_ids),
                "invalid_ids": list(invalid_ids),
                "recall_alce": recalled,
                "recall_qian": None if excluded_qian else recalled,
                "excluded_from_qian_recall": excluded_qian,
                "c_i_verdict": full_judgment.verdict if full_judgment else None,
                "c_i_reason": full_judgment.reason if full_judgment else None,
                "c_all_verdict": c_all_judgment.verdict if c_all_judgment else None,
                "c_all_reason": c_all_judgment.reason if c_all_judgment else None,
                "citations": citation_audits,
            }
        )

    total_statements = len(statements)
    alce_recall = round(alce_recalled / total_statements, 4)
    scores["alce_citation_recall"] = alce_recall

    qian_recall: float | None = None
    if qian_checkable > 0:
        qian_recall = round(qian_recalled / qian_checkable, 4)
        scores["citation_recall"] = qian_recall
    else:
        skipped["citation_recall"] = "No document-supported statements"

    alce_precision: float | None = None
    qian_precision: float | None = None
    if total_cits > 0:
        alce_precision = round(alce_relevant_cits / total_cits, 4)
        qian_precision = round(qian_relevant_cits / total_cits, 4)
        scores["alce_citation_precision"] = alce_precision
        scores["citation_precision"] = qian_precision
    else:
        skipped["alce_citation_precision"] = "No citations in response"
        skipped["citation_precision"] = "No citations in response"

    scores["alce_citation_f1"] = _compute_f1(alce_recall, alce_precision)
    if qian_recall is not None:
        scores["citation_f1"] = _compute_f1(qian_recall, qian_precision)
    else:
        skipped["citation_f1"] = "No document-supported statements"

    audit = {
        "entailment_evaluated": True,
        "validity": validity_audit,
        "counts": {
            "total_statements": total_statements,
            "qian_checkable_statements": qian_checkable,
            "qian_excluded_statements": qian_excluded,
            "alce_recalled_statements": alce_recalled,
            "qian_recalled_statements": qian_recalled,
            "total_citations": total_cits,
            "alce_relevant_citations": alce_relevant_cits,
            "qian_relevant_citations": qian_relevant_cits,
        },
        "verdict_counts": {
            "statement_level": stmt_verdicts,
            "citation_pair_level": pair_verdicts,
        },
        "statements": statement_audits,
    }
    return CitationEvaluationOutcome(scores=scores, skipped=skipped, failures=failures, audit=audit)


def aggregate_citation_audits(audits: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate dataset-level micro citation metrics and 3-way AttrScore counts."""
    total_statements = 0
    qian_checkable = 0
    qian_excluded = 0
    alce_recalled = 0
    qian_recalled = 0
    total_cits = 0
    alce_relevant = 0
    qian_relevant = 0

    total_markers = 0
    valid_markers = 0
    invalid_markers = 0
    empty_clean = 0
    empty_hallucinated = 0

    stmt_verdicts = {"supported": 0, "unsupported": 0, "contradicted": 0}
    pair_verdicts = {"supported": 0, "unsupported": 0, "contradicted": 0}
    evaluated_items = 0

    for audit in audits:
        val = audit.get("validity") or {}
        total_markers += int(val.get("total_markers") or 0)
        valid_markers += int(val.get("valid_markers") or 0)
        invalid_markers += len(val.get("invalid_markers") or ())
        if val.get("empty_context_clean"):
            empty_clean += 1
        if val.get("empty_context_hallucinated"):
            empty_hallucinated += 1

        if not audit.get("entailment_evaluated"):
            continue
        evaluated_items += 1
        counts = audit.get("counts") or {}
        total_statements += int(counts.get("total_statements") or 0)
        qian_checkable += int(counts.get("qian_checkable_statements") or 0)
        qian_excluded += int(counts.get("qian_excluded_statements") or 0)
        alce_recalled += int(counts.get("alce_recalled_statements") or 0)
        qian_recalled += int(counts.get("qian_recalled_statements") or 0)
        total_cits += int(counts.get("total_citations") or 0)
        alce_relevant += int(counts.get("alce_relevant_citations") or 0)
        qian_relevant += int(counts.get("qian_relevant_citations") or 0)

        verdicts = audit.get("verdict_counts") or {}
        for key in stmt_verdicts:
            stmt_verdicts[key] += int((verdicts.get("statement_level") or {}).get(key) or 0)
            pair_verdicts[key] += int((verdicts.get("citation_pair_level") or {}).get(key) or 0)

    qian_r = round(qian_recalled / qian_checkable, 4) if qian_checkable > 0 else None
    qian_p = round(qian_relevant / total_cits, 4) if total_cits > 0 else None
    alce_r = round(alce_recalled / total_statements, 4) if total_statements > 0 else None
    alce_p = round(alce_relevant / total_cits, 4) if total_cits > 0 else None

    return {
        "evaluated_items": evaluated_items,
        "qian_micro": {
            "recall": qian_r,
            "precision": qian_p,
            "f1": _compute_f1(qian_r, qian_p) if qian_r is not None else None,
            "recalled_statements": qian_recalled,
            "checkable_statements": qian_checkable,
            "excluded_statements": qian_excluded,
            "relevant_citations": qian_relevant,
            "total_citations": total_cits,
        },
        "alce_micro": {
            "recall": alce_r,
            "precision": alce_p,
            "f1": _compute_f1(alce_r, alce_p) if alce_r is not None else None,
            "recalled_statements": alce_recalled,
            "total_statements": total_statements,
            "relevant_citations": alce_relevant,
            "total_citations": total_cits,
        },
        "validity_micro": {
            "rate": round(valid_markers / total_markers, 4) if total_markers > 0 else None,
            "valid_markers": valid_markers,
            "invalid_markers": invalid_markers,
            "total_markers": total_markers,
            "empty_context_clean": empty_clean,
            "empty_context_hallucinated": empty_hallucinated,
        },
        "verdict_distribution": {
            "statement_level": _verdict_summary(stmt_verdicts),
            "citation_pair_level": _verdict_summary(pair_verdicts),
        },
    }


def _verdict_summary(counts: dict[str, int]) -> dict[str, Any]:
    total = sum(counts.values())
    return {
        **counts,
        "total": total,
        "contradiction_rate": round(counts["contradicted"] / total, 4) if total > 0 else None,
    }


def _compute_f1(recall: float, precision: float | None) -> float:
    if precision is None or (recall + precision) == 0.0:
        return 0.0
    return round(2.0 * recall * precision / (recall + precision), 4)
