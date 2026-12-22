"""Deterministic passage recall against fixed source spans, without an LLM judge."""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.eval.models import DatasetSample


@dataclass(frozen=True)
class ReferenceSpan:
    document_id: str
    start: int
    end: int


@lru_cache(maxsize=32)
def _normalize_offsets(text: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    offsets = []
    for offset, char in enumerate(text):
        for normalized in unicodedata.normalize("NFKC", char).casefold():
            decimal_separator = (
                normalized in ".,"
                and 0 < offset < len(text) - 1
                and text[offset - 1].isdecimal()
                and text[offset + 1].isdecimal()
            )
            if normalized.isspace() or (
                normalized in ',.;:!?*#`"()[]{}|•' and not decimal_separator
            ):
                if chars and chars[-1] != " ":
                    chars.append(" ")
                    offsets.append(offset)
            else:
                chars.append(normalized)
                offsets.append(offset)
    if chars and chars[-1] == " ":
        chars.pop()
        offsets.pop()
    return "".join(chars), offsets


def find_reference_spans(quote: str, sources: dict[str, str]) -> list[ReferenceSpan]:
    """Match exact words/symbols after case, NFKC, and formatting normalization.

    Sentence/Markdown punctuation is ignored; numbers, percent signs, and
    comparison operators are retained. No substitutions or fuzzy matches.
    """
    normalized, _ = _normalize_offsets(quote)
    if not normalized:
        return []
    spans = []
    for document_id, text in sources.items():
        source, offsets = _normalize_offsets(text)
        start = source.find(normalized)
        while start >= 0:
            end = start + len(normalized)
            left_boundary = start == 0 or not (
                source[start - 1].isalnum() or source[start - 1] in "_.,"
            )
            right_boundary = end == len(source) or not (
                source[end].isalnum() or source[end] in "_.,"
            )
            if left_boundary and right_boundary:
                spans.append(ReferenceSpan(document_id, offsets[start], offsets[end - 1] + 1))
            start = source.find(normalized, start + 1)
    return spans


def passage_recall(
    references: list[list[ReferenceSpan]],
    chunks: list[dict[str, Any]],
    sources: dict[str, str],
) -> float | None:
    """Fraction of reference passages fully covered by retrieved source spans.

    Alternative occurrences satisfy the same passage once. Whitespace gaps are
    allowed. Missing ground truth makes a query unscorable, rather than reducing
    its denominator or treating an unverifiable quote as a retrieval miss.
    """
    if not references or any(not alternatives for alternatives in references):
        return None
    intervals: dict[str, list[tuple[int, int]]] = {}
    for chunk in chunks:
        intervals.setdefault(chunk["document_id"], []).append(
            (chunk["start_char"], chunk["end_char"])
        )
    for spans in intervals.values():
        spans.sort()

    recovered = 0
    for alternatives in references:
        for reference in alternatives:
            cursor = reference.start
            text = sources[reference.document_id]
            for start, end in intervals.get(reference.document_id, []):
                if end <= cursor:
                    continue
                if start > cursor and text[cursor : min(start, reference.end)].strip():
                    break
                cursor = max(cursor, end)
                if cursor >= reference.end:
                    break
            if cursor >= reference.end:
                recovered += 1
                break
    return recovered / len(references)


def load_ocr_sources(cache_dir: Path, corpus_path: Path | None = None) -> dict[str, str]:
    """Load full OCR texts keyed by document_id from an OCR cache directory."""
    if not cache_dir.is_dir():
        raise FileNotFoundError(f"OCR cache directory not found: {cache_dir}")

    allowed_ids: set[str] | None = None
    if corpus_path is not None:
        if not corpus_path.is_file():
            raise FileNotFoundError(f"Corpus manifest not found: {corpus_path}")
        payload = json.loads(corpus_path.read_text(encoding="utf-8"))
        allowed_ids = {
            str(doc["document_id"])
            for doc in payload.get("documents", [])
            if isinstance(doc, dict) and doc.get("document_id")
        }

    sources: dict[str, str] = {}
    for entry in sorted(cache_dir.iterdir()):
        if not entry.is_dir():
            continue
        if allowed_ids is not None and entry.name not in allowed_ids:
            continue
        pages_path = entry / "pages.json"
        if not pages_path.is_file():
            continue
        pages = json.loads(pages_path.read_text(encoding="utf-8")).get("pages", [])
        text = "\n\n".join(
            str(page.get("extracted_text") or "")
            for page in sorted(pages, key=lambda item: int(item.get("page", 0)))
            if page.get("extracted_text")
        ).strip()
        if text:
            sources[entry.name] = text

    if not sources:
        raise ValueError(f"No OCR documents loaded from {cache_dir}")
    return sources


def score_passage_recall(
    sample: DatasetSample,
    retrieved_contexts: list[str],
    retrieved_chunks: list[dict[str, Any]],
    sources: dict[str, str],
) -> tuple[float | None, str | None]:
    """Compute deterministic passage recall for one sample, returning (score, failure_reason)."""
    if sample.metadata.get("answerable") is False or not sample.reference_contexts:
        return None, None

    references = _resolve_reference_spans(sample, sources)
    if any(not alternatives for alternatives in references):
        return None, "Reference context not found in OCR cache"

    chunk_spans, unlocated_count = _resolve_chunk_spans(
        sample, retrieved_contexts, retrieved_chunks, sources
    )
    score = passage_recall(references, chunk_spans, sources)
    if score is None:
        return None, "Reference context not found in OCR cache"
    if unlocated_count > 0 and score < 1.0:
        return None, "Retrieved context span not found in OCR cache"
    return round(score, 4), None


def _resolve_reference_spans(
    sample: DatasetSample,
    sources: dict[str, str],
) -> list[list[ReferenceSpan]]:
    raw_refs = sample.metadata.get("source_refs")
    if isinstance(raw_refs, list) and len(raw_refs) == len(sample.reference_contexts):
        exact: list[list[ReferenceSpan]] = []
        all_exact = True
        for quote, ref in zip(sample.reference_contexts, raw_refs, strict=True):
            if not isinstance(ref, dict):
                all_exact = False
                break
            doc = ref.get("document_id")
            start = ref.get("start_char")
            end = ref.get("end_char")
            if (
                isinstance(doc, str)
                and isinstance(start, int)
                and isinstance(end, int)
                and 0 <= start < end <= len(sources.get(doc, ""))
                and sources[doc][start:end] == quote
            ):
                exact.append([ReferenceSpan(doc, start, end)])
            else:
                all_exact = False
                break
        if all_exact:
            return exact

    return [find_reference_spans(quote, sources) for quote in sample.reference_contexts]


def _resolve_chunk_spans(
    sample: DatasetSample,
    retrieved_contexts: list[str],
    retrieved_chunks: list[dict[str, Any]],
    sources: dict[str, str],
) -> tuple[list[dict[str, Any]], int]:
    in_context_chunks = [chunk for chunk in retrieved_chunks if chunk.get("in_context")]
    direct_pool = in_context_chunks or retrieved_chunks
    direct_spans = [
        {
            "document_id": chunk["document_id"],
            "start_char": chunk["start_char"],
            "end_char": chunk["end_char"],
        }
        for chunk in direct_pool
        if _has_valid_span(chunk, sources)
    ]
    if direct_spans and len(direct_spans) == len(direct_pool):
        return direct_spans, 0

    hinted_docs = [
        doc
        for doc in (
            *(_chunk_doc_id(chunk) for chunk in retrieved_chunks),
            *(sample.metadata.get("source_doc_ids") or []),
        )
        if isinstance(doc, str) and doc in sources
    ]
    ordered_docs = list(dict.fromkeys([*hinted_docs, *sources]))

    spans: list[dict[str, Any]] = []
    unlocated = 0
    for index, context in enumerate(retrieved_contexts):
        if not context:
            continue
        preferred = (
            _chunk_doc_id(retrieved_chunks[index]) if index < len(retrieved_chunks) else None
        )
        candidates = (
            [preferred, *(doc for doc in ordered_docs if doc != preferred)]
            if preferred and preferred in sources
            else ordered_docs
        )
        matched = _locate_context(context, candidates, sources)
        if matched is None:
            unlocated += 1
        else:
            spans.append(matched)
    return spans, unlocated


def _has_valid_span(chunk: dict[str, Any], sources: dict[str, str]) -> bool:
    doc = chunk.get("document_id")
    start = chunk.get("start_char")
    end = chunk.get("end_char")
    return (
        isinstance(doc, str)
        and doc in sources
        and isinstance(start, int)
        and isinstance(end, int)
        and 0 <= start < end <= len(sources[doc])
    )


def _chunk_doc_id(chunk: dict[str, Any]) -> str | None:
    doc = chunk.get("document_id")
    if isinstance(doc, str) and doc:
        return doc
    chunk_id = chunk.get("chunk_id")
    if isinstance(chunk_id, str) and ":chunk:" in chunk_id:
        return chunk_id.split(":chunk:", 1)[0]
    return None


def _locate_context(
    context: str,
    candidate_docs: list[str],
    sources: dict[str, str],
) -> dict[str, Any] | None:
    for doc_id in candidate_docs:
        pos = sources[doc_id].find(context)
        if pos >= 0:
            return {
                "document_id": doc_id,
                "start_char": pos,
                "end_char": pos + len(context),
            }
    return None
