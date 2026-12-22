"""Passage recall uses source evidence that stays fixed across chunking strategies."""

import json
from pathlib import Path

import pytest

from src.eval.models import DatasetSample
from src.eval.retrieval_recall import (
    find_reference_spans,
    load_ocr_sources,
    passage_recall,
    score_passage_recall,
)


@pytest.mark.parametrize(
    "quote, source",
    [
        ("semester 14", "semester 140"),
        ("IPK >= 3", "IPK >= 30"),
        ("IPK >= 3", "IPK >= 3.5"),
        ("wajib", "diwajibkan"),
    ],
)
def test_reference_matches_require_complete_words_and_numbers(quote: str, source: str) -> None:
    assert find_reference_spans(quote, {"doc": source}) == []


def test_recall_uses_union_of_source_spans_across_chunk_boundaries() -> None:
    sources = {"doc": "Mahasiswa wajib membayar administrasi sebelum perwalian."}
    references = [find_reference_spans("wajib membayar administrasi", sources)]
    chunks = [
        {"document_id": "doc", "start_char": 0, "end_char": 24},
        {"document_id": "doc", "start_char": 24, "end_char": len(sources["doc"])},
    ]

    assert passage_recall(references, chunks, sources) == 1.0
    assert passage_recall(references, chunks[:1], sources) == 0.0
    assert (
        passage_recall(references, [{**chunk, "document_id": "wrong"} for chunk in chunks], sources)
        == 0.0
    )


def test_reference_matching_normalizes_whitespace_and_unicode_without_fuzzy_matches() -> None:
    sources = {"doc": "Syarat:\n\nBayar\u00a0administrasi ５０% sebelum ujian."}
    spans = find_reference_spans("Bayar administrasi 50%", sources)

    assert len(spans) == 1
    span = spans[0]
    assert sources["doc"][span.start : span.end] == "Bayar\u00a0administrasi ５０%"
    assert find_reference_spans("Lunas seluruh administrasi", sources) == []
    assert passage_recall([[]], [], sources) is None


def test_reference_matching_ignores_markdown_but_preserves_comparison_operators() -> None:
    sources = {"doc": "**Nilai** minimal: >= ５０%."}
    assert find_reference_spans("nilai minimal >= 50%", sources)
    assert find_reference_spans("nilai minimal <= 50%", sources) == []


def test_recall_counts_duplicate_occurrences_as_one_reference_and_ignores_whitespace_gaps() -> None:
    sources = {"doc": "Aturan sama.\n\nAturan sama."}
    references = [find_reference_spans("Aturan sama.", sources)]
    chunks = [{"document_id": "doc", "start_char": 14, "end_char": 26}]
    assert passage_recall(references, chunks, sources) == 1.0
    assert passage_recall([], chunks, sources) is None

    reference = [find_reference_spans("sama. Aturan", sources)]
    split = [
        {"document_id": "doc", "start_char": 7, "end_char": 12},
        {"document_id": "doc", "start_char": 14, "end_char": 20},
    ]
    assert passage_recall(reference, split, sources) == 1.0


def test_load_ocr_sources_and_score_passage_recall_from_cache_and_chunks(tmp_path: Path) -> None:
    doc_dir = tmp_path / "ocr_cache" / "doc-1"
    doc_dir.mkdir(parents=True)
    (doc_dir / "pages.json").write_text(
        json.dumps(
            {
                "pages": [
                    {"page": 1, "extracted_text": "Syarat umum MBKM."},
                    {"page": 2, "extracted_text": "IPK minimal 3.0 dan SKS minimal 70."},
                ]
            }
        ),
        encoding="utf-8",
    )
    corpus_path = tmp_path / "corpus.json"
    corpus_path.write_text(json.dumps({"documents": [{"document_id": "doc-1"}]}), encoding="utf-8")

    sources = load_ocr_sources(tmp_path / "ocr_cache", corpus_path=corpus_path)
    assert sources == {"doc-1": "Syarat umum MBKM.\n\nIPK minimal 3.0 dan SKS minimal 70."}

    sample = DatasetSample(
        id="q_001",
        user_input="Syarat MBKM?",
        reference="IPK minimal 3.0.",
        reference_contexts=("IPK minimal 3.0",),
        metadata={"answerable": True},
    )
    score, failure = score_passage_recall(
        sample=sample,
        retrieved_contexts=["IPK minimal 3.0 dan SKS minimal 70."],
        retrieved_chunks=[
            {
                "chunk_id": "doc-1:chunk:0",
                "document_id": "doc-1",
                "start_char": 19,
                "end_char": 54,
                "in_context": True,
            }
        ],
        sources=sources,
    )
    assert (score, failure) == (1.0, None)

    # Fallback without start_char/end_char locates retrieved_contexts text directly in OCR sources.
    score_fallback, failure_fallback = score_passage_recall(
        sample=sample,
        retrieved_contexts=["IPK minimal 3.0 dan SKS minimal 70."],
        retrieved_chunks=[],
        sources=sources,
    )
    assert (score_fallback, failure_fallback) == (1.0, None)

    # Unanswerable questions skip passage_recall cleanly without error.
    unanswerable = DatasetSample(
        id="q_002",
        user_input="Tidak ada?",
        reference="Tidak tersedia.",
        reference_contexts=(),
        metadata={"answerable": False},
    )
    assert score_passage_recall(unanswerable, ["Syarat umum MBKM."], [], sources) == (None, None)
