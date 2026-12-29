"""Offline contracts for the worked examples used in chapter V."""

import json
from pathlib import Path

import pytest

from scripts.rag_evaluation import load_cases
from src.eval.dataset import load_dataset

PACK = (
    Path(__file__).resolve().parents[3]
    / "experiments"
    / "rag_evaluation"
    / "archive"
    / "sample_pack_nov2026"
)


def test_example_splits_and_scenarios() -> None:
    dev = load_dataset(PACK / "development.jsonl")
    final = load_dataset(PACK / "final.jsonl")
    scenarios = load_cases(PACK / "scenarios.jsonl")
    all_cases = (
        load_cases(PACK / "development.jsonl") + load_cases(PACK / "final.jsonl") + scenarios
    )
    assert len({case["id"] for case in all_cases}) == len(all_cases)
    assert {s.user_input for s in dev}.isdisjoint(s.user_input for s in final)
    assert {s.metadata["question_type"] for s in final} == {"simple", "multi_doc", "conditional"}
    assert {s["group"] for s in scenarios} == {
        "empty",
        "partial",
        "follow_up",
        "ambiguous",
        "topic_switch",
    }
    for sample in dev + final:
        refs = sample.metadata["source_refs"]
        assert len(refs) == len(sample.reference_contexts) > 0
        for ref, quote in zip(refs, sample.reference_contexts, strict=True):
            assert ref["end_char"] - ref["start_char"] == len(quote)


def test_duplicate_case_would_overwrite_fixture(tmp_path: Path) -> None:
    row = json.dumps({"id": "S1", "group": "empty", "turns": ["Q?"], "criteria": ["A"]})
    dataset = tmp_path / "scenarios.jsonl"
    dataset.write_text(f"{row}\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="S1"):
        load_cases(dataset)
