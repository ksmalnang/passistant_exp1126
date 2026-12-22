"""Unit tests for fixture responses and citation stripping."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.eval.models import DatasetSample
from src.eval.pipeline import LivePipeline, apply_fixtures, load_fixtures, strip_citations
from src.graphs.workflow import build_fallback_response
from src.utils.state import AgentState


def _sample(sample_id: str = "q_001") -> DatasetSample:
    return DatasetSample(id=sample_id, user_input="Question?", reference="Reference.")


def test_strip_citations_removes_markers_and_sources_block() -> None:
    cleaned = strip_citations("Jawabannya 144 SKS [1].\n\nSources:\n- kurikulum.pdf")

    assert cleaned == "Jawabannya 144 SKS ."


def test_strip_citations_unwraps_markdown_emphasis() -> None:
    cleaned = strip_citations("Periode cuti adalah **1 Juli sampai 30 September** [2].")

    assert cleaned == "Periode cuti adalah 1 Juli sampai 30 September ."


def test_fixture_mode_uses_response_and_contexts_from_file() -> None:
    results = apply_fixtures(
        [_sample()],
        {"q_001": {"response": "Fresh answer [1].", "retrieved_contexts": ["a", "b"]}},
    )

    assert results[0].response == "Fresh answer [1]."
    assert results[0].retrieved_contexts == ["a", "b"]


def test_fixture_mode_requires_every_sample() -> None:
    with pytest.raises(ValueError, match="q_001"):
        apply_fixtures([_sample()], {})


def test_load_fixtures_reads_json_object(tmp_path: Path) -> None:
    path = tmp_path / "responses.json"
    path.write_text('{"q_001": {"response": "a"}}', encoding="utf-8")

    assert load_fixtures(path) == {"q_001": {"response": "a"}}


async def test_live_pipeline_requires_response_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.clients.llm.get_response_llm", lambda: None)
    monkeypatch.setattr("src.utils.vector_store.VectorStoreTools", lambda: object())

    with pytest.raises(RuntimeError, match="Live evaluation needs a response LLM"):
        await LivePipeline().run([_sample()])


def _patch_live_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    retrieval_update: dict[str, Any],
    response_update: dict[str, Any] | None = None,
) -> list[AgentState]:
    class DummyLLM:
        streaming = True

    class DummyVectorTools:
        retrieval_strategy = "reranker"

    class FakeRetrievalNode:
        def __init__(self, **_: Any) -> None:
            self.top_k = 5
            self.graph_expander = None

        async def run(self, state: AgentState) -> dict[str, Any]:
            return dict(retrieval_update)

    generated_states: list[AgentState] = []

    class FakeResponseService:
        def __init__(self, **_: Any) -> None:
            pass

        def generate(self, state: AgentState) -> dict[str, Any]:
            raise AssertionError("LivePipeline should await agenerate(), not sync generate()")

        async def agenerate(self, state: AgentState) -> dict[str, Any]:
            generated_states.append(state)
            return dict(response_update or {"draft_response": "Jawaban [1]."})

    monkeypatch.setattr("src.clients.llm.get_response_llm", lambda: DummyLLM())
    monkeypatch.setattr("src.clients.llm.get_rewrite_llm", lambda: None)
    monkeypatch.setattr("src.utils.vector_store.VectorStoreTools", DummyVectorTools)
    monkeypatch.setattr("src.utils.nodes.retrieval.RetrievalNode", FakeRetrievalNode)
    monkeypatch.setattr(
        "src.services.response_generation.ResponseGenerationService", FakeResponseService
    )
    return generated_states


async def test_live_pipeline_records_only_generator_cited_contexts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        {"chunk_id": "c1", "text": "Konteks kuat", "score": 0.85, "filename": "a.pdf"},
        {"chunk_id": "c2", "text": "Konteks lemah", "score": -0.4, "filename": "b.pdf"},
    ]
    generated = _patch_live_dependencies(monkeypatch, {"retrieved_chunks": chunks})

    results = await LivePipeline().run([_sample()])

    assert len(generated) == 1
    assert results[0].response == "Jawaban [1]."
    assert results[0].retrieved_contexts == ["Konteks kuat"]
    assert [chunk["chunk_id"] for chunk in results[0].retrieved_chunks] == ["c1", "c2"]
    assert results[0].failures == {}


async def test_live_pipeline_uses_workflow_fallback_when_retrieval_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generated = _patch_live_dependencies(monkeypatch, {"retrieved_chunks": []})

    results = await LivePipeline().run([_sample()])

    assert generated == []
    assert results[0].response == build_fallback_response(AgentState())["draft_response"]
    assert results[0].retrieved_contexts == []
    assert results[0].failures == {}


async def test_live_pipeline_marks_response_error_as_pipeline_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [{"chunk_id": "c1", "text": "Konteks kuat", "score": 0.9, "filename": "a.pdf"}]
    _patch_live_dependencies(
        monkeypatch,
        {"retrieved_chunks": chunks},
        response_update={
            "draft_response": "I apologize, but I encountered an error processing your request.",
            "error": "openrouter timeout",
        },
    )

    results = await LivePipeline().run([_sample()])

    assert results[0].response == ""
    assert results[0].retrieved_contexts == ["Konteks kuat"]
    assert results[0].failures == {"pipeline": "openrouter timeout"}


async def test_live_pipeline_marks_retrieval_error_as_pipeline_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generated = _patch_live_dependencies(
        monkeypatch, {"error": "Retrieval failed due to Qdrant outage"}
    )

    results = await LivePipeline().run([_sample()])

    assert generated == []
    assert results[0].response == ""
    assert results[0].retrieved_contexts == []
    assert results[0].failures == {"pipeline": "Retrieval failed due to Qdrant outage"}


async def test_live_pipeline_can_skip_response_generation_and_records_chunk_spans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        {
            "chunk_id": "doc1:chunk:0",
            "document_id": "doc1",
            "start_char": 10,
            "end_char": 22,
            "text": "Konteks kuat",
            "score": 0.9,
            "filename": "a.pdf",
        }
    ]
    generated = _patch_live_dependencies(monkeypatch, {"retrieved_chunks": chunks})

    result = await LivePipeline().run_one(_sample(), generate_responses=False)

    assert generated == []
    assert result.response == ""
    assert result.retrieved_contexts == ["Konteks kuat"]
    assert result.retrieved_chunks[0]["document_id"] == "doc1"
    assert result.retrieved_chunks[0]["start_char"] == 10
    assert result.retrieved_chunks[0]["end_char"] == 22
    assert result.retrieved_chunks[0]["in_context"] is True


def test_load_fixtures_reads_saved_evaluation_report_json(tmp_path: Path) -> None:
    report_path = tmp_path / "report.json"
    report_path.write_text(
        '{"run": {"name": "r1"}, "samples": [{"id": "q_001", "response": "ok", '
        '"retrieved_contexts": ["ctx"], "retrieved_chunks": [{"chunk_id": "c1"}]}]}',
        encoding="utf-8",
    )

    loaded = load_fixtures(report_path)
    assert loaded == {
        "q_001": {
            "response": "ok",
            "retrieved_contexts": ["ctx"],
            "retrieved_chunks": [{"chunk_id": "c1"}],
        }
    }
    results = apply_fixtures([_sample()], loaded)
    assert results[0].retrieved_chunks == [{"chunk_id": "c1"}]
