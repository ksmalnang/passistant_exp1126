"""Recursive token chunks that retain exact character spans in the source text."""

import re
from collections import deque
from itertools import pairwise

import tiktoken


def split_token_spans(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
    separators: list[str],
    encoding_name: str = "cl100k_base",
) -> list[tuple[int, int]]:
    """Return nonempty source spans bounded by tokens, preferring ordered separators.

    Overlap retains whole separator-delimited pieces up to the token target.
    Carrying spans through recursion avoids ambiguous searches in repeated text.
    """
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be nonnegative and smaller than chunk_size")
    encoder = tiktoken.get_encoding(encoding_name)

    def count(start: int, end: int) -> int:
        return len(encoder.encode_ordinary(text[start:end].strip()))

    def merge(parts: list[tuple[int, int]]) -> list[tuple[int, int]]:
        merged = []
        window: deque[tuple[int, int]] = deque()
        for start, end in parts:
            if window and count(window[0][0], end) > chunk_size:
                merged.append((window[0][0], window[-1][1]))
                while window and (
                    count(window[0][0], window[-1][1]) > chunk_overlap
                    or count(window[0][0], end) > chunk_size
                ):
                    window.popleft()
            window.append((start, end))
        if window:
            merged.append((window[0][0], window[-1][1]))
        return merged

    def split(start: int, end: int, remaining: list[str]) -> list[tuple[int, int]]:
        separator = ""
        following: list[str] = []
        for index, candidate in enumerate(remaining):
            if not candidate or text.find(candidate, start, end) >= 0:
                separator = candidate
                following = remaining[index + 1 :]
                break
        if separator:
            starts = (
                [start]
                + [
                    match.start()
                    for match in re.compile(re.escape(separator)).finditer(text, start, end)
                    if match.start() > start
                ]
                + [end]
            )
        else:
            starts = list(range(start, end + 1))
        spans = []
        small = []
        for left, right in pairwise(starts):
            if count(left, right) <= chunk_size:
                small.append((left, right))
            else:
                spans.extend(merge(small))
                small = []
                if right - left == 1:
                    raise ValueError("chunk_size cannot contain a single Unicode character")
                spans.extend(split(left, right, following))
        return spans + merge(small)

    spans = []
    for start, end in split(0, len(text), separators):
        raw = text[start:end]
        left = start + len(raw) - len(raw.lstrip())
        right = start + len(raw.rstrip())
        if left < right:
            spans.append((left, right))
    return spans


_CENTER_DIV_RE = re.compile(
    r"<div\s+align=[\"']center[\"']\s*>(.*?)</div>",
    re.IGNORECASE | re.DOTALL,
)
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.MULTILINE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NOISE_HEADING_RE = re.compile(r"^(?:kpt\s*\d|halaman\b|\d+$|\|)", re.IGNORECASE)
_CHAPTER_HEADING_RE = re.compile(
    r"^(?:bab\s+[ivx0-9]+|[ivx]+\.\s+\S|\d+\s+[A-Z])",
    re.IGNORECASE,
)
_SECTION_HEADING_RE = re.compile(
    r"^(?:[ivx]+\.\d+|\d+\.\d+)(?!\.\d)\b|^[A-Z]\.\s+\S",
    re.IGNORECASE,
)
_SUBSECTION_HEADING_RE = re.compile(r"^\d+\.\d+\.\d+\b")


def _heading_level(title: str, *, hashes: int = 0, centered: bool = False) -> int:
    if _CHAPTER_HEADING_RE.match(title) or hashes == 1:
        return 1
    if _SECTION_HEADING_RE.match(title):
        return 2
    if _SUBSECTION_HEADING_RE.match(title) or centered or hashes >= 3:
        return 4
    return 3


def _clean_heading(raw: str) -> str | None:
    cleaned = " ".join(_HTML_TAG_RE.sub(" ", raw).split()).strip("# ").strip()
    if len(cleaned) < 3 or len(cleaned) > 90:
        return None
    if _NOISE_HEADING_RE.match(cleaned) or "..." in cleaned:
        return None
    return cleaned


def _extract_headings(text: str) -> list[tuple[int, int, int, str]]:
    found: list[tuple[int, int, int, str]] = []
    div_spans: list[tuple[int, int]] = []
    for match in _CENTER_DIV_RE.finditer(text):
        div_spans.append((match.start(), match.end()))
        inner = match.group(1).strip()
        md = re.match(r"^(#{1,4})\s+(.+)$", " ".join(inner.split()))
        hashes = len(md.group(1)) if md else 0
        raw_title = md.group(2) if md else inner
        title = _clean_heading(raw_title)
        if title:
            level = _heading_level(title, hashes=hashes, centered=not md)
            found.append((match.start(), match.end(), level, title))
    for match in _MD_HEADING_RE.finditer(text):
        pos = match.start()
        if any(d_start <= pos < d_end for d_start, d_end in div_spans):
            continue
        title = _clean_heading(match.group(2))
        if title:
            level = _heading_level(title, hashes=len(match.group(1)))
            found.append((pos, match.end(), level, title))
    found.sort(key=lambda item: item[0])
    return found


def build_chunk_breadcrumbs(
    text: str,
    spans: list[tuple[int, int]],
) -> list[str | None]:
    """Resolve the active section breadcrumb for each (start, end) character span."""
    headings = _extract_headings(text)
    if not headings:
        return [None] * len(spans)

    breadcrumbs: list[str | None] = []
    for start, end in spans:
        cutoff = start
        for h_start, h_end, _, _ in headings:
            if h_start < cutoff:
                continue
            if h_start >= end or text[cutoff:h_start].strip():
                break
            cutoff = h_end

        stack: dict[int, str] = {}
        for h_start, _, level, title in headings:
            if h_start >= cutoff:
                break
            stack[level] = title
            for deeper in [k for k in stack if k > level]:
                del stack[deeper]

        ordered = [stack[k] for k in sorted(stack)][-3:]
        breadcrumbs.append(" > ".join(ordered) if ordered else None)
    return breadcrumbs
