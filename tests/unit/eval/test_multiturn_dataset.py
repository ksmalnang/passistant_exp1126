"""Unit tests for multi-turn dataset parsing, strict validation, and stats."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.eval.dataset import DatasetError
from src.eval.multiturn.dataset import (
    load_multiturn_dataset,
    multiturn_dataset_stats,
    write_multiturn_dataset,
)
from src.eval.multiturn.models import ConversationSample, TurnSample
from src.eval.retrieval_recall import load_ocr_sources


def _write_rows(path: Path, rows: list[object]) -> Path:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def test_roundtrip_and_stats(tmp_path: Path) -> None:
    conversations = [
        ConversationSample(
            id="c_01",
            turns=(
                TurnSample(user_input="Halo!", metadata={"turn_type": "greeting"}),
                TurnSample(
                    user_input="Berapa SKS semester III?",
                    reference="18 SKS.",
                    reference_contexts=("Jumlah 18 SKS.",),
                    metadata={"turn_type": "initial", "answerable": True},
                ),
                TurnSample(
                    user_input="Praktikumnya berapa?",
                    standalone_query="Berapa SKS praktikum semester III?",
                    reference="3 SKS.",
                    reference_contexts=("Praktikum 3 SKS.",),
                    metadata={"turn_type": "follow_up", "answerable": True},
                ),
            ),
            reference="Mahasiswa tahu total 18 SKS dan 3 SKS praktikum.",
            reference_topics=("kurikulum",),
            metadata={"category": "follow_up", "topic": "kurikulum", "dataset_version": "v1"},
        ),
        ConversationSample(
            id="c_02",
            turns=(
                TurnSample(
                    user_input="Cek NIM saya dong",
                    reference="Data pribadi berdasarkan NIM tidak tersedia.",
                    metadata={"turn_type": "unanswerable", "answerable": False},
                ),
            ),
            metadata={"category": "unanswerable", "topic": "akademik", "dataset_version": "v1"},
        ),
    ]

    path = tmp_path / "mt.jsonl"
    write_multiturn_dataset(path, conversations)
    loaded = load_multiturn_dataset(path)
    assert loaded == conversations

    stats = multiturn_dataset_stats(loaded)
    assert stats["conversations"] == 2
    assert stats["total_turns"] == 4
    assert stats["min_turns"] == 1
    assert stats["max_turns"] == 3
    assert stats["evaluative_turns"] == 3
    assert stats["non_evaluative_turns"] == 1
    assert stats["unanswerable_turns"] == 1
    assert stats["turns_with_standalone_query"] == 1
    assert stats["conversations_with_reference"] == 1
    assert stats["conversations_with_reference_topics"] == 1
    assert stats["expected_skips"] == {
        "non_evaluative_turns": 1,
        "context_recall_and_passage_recall_unanswerable_turns": 1,
        "conversations_without_reference": 1,
        "conversations_without_reference_topics": 1,
    }


def test_rejects_unanswerable_turn_without_reference(tmp_path: Path) -> None:
    path = _write_rows(
        tmp_path / "bad_unanswerable.jsonl",
        [
            {
                "id": "c_01",
                "turns": [
                    {
                        "user_input": "Cek status NIM saya",
                        "metadata": {"turn_type": "greeting", "answerable": False},
                    }
                ],
            }
        ],
    )
    with pytest.raises(DatasetError, match="answerable=false turn requires a non-empty reference"):
        load_multiturn_dataset(path)


def test_rejects_missing_reference_unless_explicitly_non_evaluative(tmp_path: Path) -> None:
    bad_path = _write_rows(
        tmp_path / "bad_missing_ref.jsonl",
        [
            {
                "id": "c_01",
                "turns": [
                    {"user_input": "Syarat skripsi apa?", "metadata": {"turn_type": "initial"}}
                ],
            }
        ],
    )
    with pytest.raises(DatasetError, match="missing reference is only allowed on non-evaluative"):
        load_multiturn_dataset(bad_path)

    ok_path = _write_rows(
        tmp_path / "ok_non_eval.jsonl",
        [
            {
                "id": "c_01",
                "turns": [
                    {"user_input": "Halo!", "metadata": {"turn_type": "greeting"}},
                    {
                        "user_input": "Maksud saya semester 3",
                        "metadata": {"turn_type": "clarification"},
                    },
                    {"user_input": "Makasih ya", "metadata": {"turn_type": "chitchat"}},
                    {"user_input": "Oke siap", "metadata": {"evaluate_rag": False}},
                ],
            }
        ],
    )
    loaded = load_multiturn_dataset(ok_path)
    assert len(loaded[0].turns) == 4


def test_rejects_duplicate_ids_and_malformed_rows(tmp_path: Path) -> None:
    path = tmp_path / "invalid.jsonl"
    path.write_text(
        "\n".join(
            [
                "{broken json",
                json.dumps({"id": "dup", "turns": [{"user_input": "Q1", "reference": "A1"}]}),
                json.dumps({"id": "dup", "turns": [{"user_input": "Q2", "reference": "A2"}]}),
                json.dumps({"id": "empty_turns", "turns": []}),
                json.dumps(
                    {
                        "id": "bad_meta",
                        "turns": [
                            {
                                "user_input": "Q",
                                "reference": "A",
                                "metadata": {"answerable": "yes", "question_type": "unknown"},
                            }
                        ],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetError) as exc_info:
        load_multiturn_dataset(path)

    joined = "\n".join(exc_info.value.errors)
    assert "invalid JSON" in joined
    assert "duplicate conversation id 'dup'" in joined
    assert "turns must be a non-empty list" in joined
    assert "metadata.question_type" in joined


def test_starter_sample_dataset_validates_and_matches_ocr_spans() -> None:
    dataset_path = Path("tests/fixtures/eval/multiturn_sample_v1.jsonl")
    conversations = load_multiturn_dataset(dataset_path)
    assert len(conversations) == 6

    cache_dir = Path("data/processed/ocr_cache")
    corpus_path = Path("experiments/rag_evaluation/corpus.json")
    if not cache_dir.is_dir() or not corpus_path.is_file():
        pytest.skip("Local OCR cache not present")

    sources = load_ocr_sources(cache_dir, corpus_path=corpus_path)
    for conv in conversations:
        for turn in conv.turns:
            raw_refs = turn.metadata.get("source_refs") or []
            if not turn.reference_contexts:
                continue
            assert len(raw_refs) == len(turn.reference_contexts)
            for quote, ref in zip(turn.reference_contexts, raw_refs, strict=True):
                doc_id = ref["document_id"]
                assert sources[doc_id][ref["start_char"] : ref["end_char"]] == quote
