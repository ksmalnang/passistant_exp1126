"""Neighbor context from Qdrant after the final reranked seed selection."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams

from src.config import get_settings
from src.utils.nodes.retrieval import RetrievalNode
from src.utils.state import AgentState
from src.utils.vector_store import VectorStoreTools


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch):
    client = QdrantClient(":memory:")
    client.create_collection(
        "neighbors", vectors_config=VectorParams(size=2, distance=Distance.COSINE)
    )
    points = []
    for document_id, count in (("a", 6), ("b", 2)):
        for index in range(count):
            points.append(
                PointStruct(
                    id=len(points),
                    vector=[1.0, 0.0],
                    payload={
                        "chunk_id": f"{document_id}:chunk:{index}",
                        "document_id": document_id,
                        "chunk_index": index,
                        "text": f"{document_id} excerpt {index}",
                        "filename": f"{document_id}.pdf",
                        "doc_title": document_id.upper(),
                        "document_type": "other",
                        "chunk_type": "chunk",
                        "source_locations": [{"page": index}],
                    },
                )
            )
    client.upsert("neighbors", points)
    embeddings = SimpleNamespace(
        aembed_query=AsyncMock(return_value=[1.0, 0.0]),
        aembed_documents=AsyncMock(return_value=[[1.0, 0.0]]),
    )
    monkeypatch.setattr("src.utils.vector_store.tools.get_embeddings", lambda: embeddings)
    monkeypatch.setattr(get_settings(), "GRAPH_RAG_ENABLED", False)
    cache = Mock()
    cache.get_json.return_value = None
    tools = VectorStoreTools(client=client, cache=cache)
    tools.collection_name = "neighbors"
    tools.retrieval_strategy = "reranker"
    tools.reranker_candidate_multiplier = 10
    yield tools
    client.close()


async def test_unit_neighbors_stay_in_document_and_deduplicate_overlapping_windows(
    store: VectorStoreTools,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scroll = store.client.scroll
    monkeypatch.setattr(store.client, "scroll", lambda **kwargs: scroll(**{**kwargs, "limit": 1}))
    seeds = [
        {"chunk_id": "a:chunk:1", "document_id": "a", "chunk_index": 1, "score": 0.9},
        {"chunk_id": "a:chunk:3", "document_id": "a", "chunk_index": 3, "score": 0.8},
        {"chunk_id": "b:chunk:0", "document_id": "b", "chunk_index": 0, "score": 0.7},
    ]

    expanded = await store.expand_neighbors(seeds)

    assert expanded[:3] == seeds
    neighbors = expanded[3:]
    assert [chunk["chunk_id"] for chunk in neighbors] == [
        "a:chunk:0",
        "a:chunk:2",
        "a:chunk:4",
        "b:chunk:1",
    ]
    assert neighbors[1]["neighbor_of"] == "a:chunk:1"
    assert neighbors[1]["source_locations"] == [{"page": 2}]
    assert neighbors[1]["filename"] == "a.pdf"
    assert neighbors[1]["doc_title"] == "A"
    assert neighbors[1]["score"] == neighbors[1]["final_score"] == 0.9
    assert all(chunk["origin"] == "neighbor" for chunk in neighbors)
    assert all("reranker_score" not in chunk for chunk in neighbors)


async def test_unit_neighbors_skip_empty_or_legacy_seeds_without_querying(
    store: VectorStoreTools,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scroll = Mock()
    monkeypatch.setattr(store.client, "scroll", scroll)
    seeds = [{"chunk_id": "legacy", "text": "old excerpt", "score": 0.9}]

    assert await store.expand_neighbors([]) == []
    assert await store.expand_neighbors(seeds) == seeds
    scroll.assert_not_called()


async def test_unit_neighbors_preserve_ranked_seeds_and_skip_unavailable_positions(
    store: VectorStoreTools,
) -> None:
    seeds = [
        {"chunk_id": "a:chunk:5", "document_id": "a", "chunk_index": 5, "score": 0.9},
        {"chunk_id": "a:chunk:4", "document_id": "a", "chunk_index": 4, "score": 0.8},
        {"chunk_id": "legacy", "document_id": "a", "score": 0.7},
    ]

    expanded = await store.expand_neighbors(seeds)

    assert expanded[:3] == seeds
    assert [chunk["chunk_id"] for chunk in expanded[3:]] == ["a:chunk:3"]
    assert expanded[1]["score"] == 0.8
    assert "origin" not in expanded[1]


@pytest.mark.parametrize("token_budget", [8192, 4, 1])
async def test_unit_retrieval_adds_neighbors_after_final_reranked_top_k(
    store: VectorStoreTools,
    monkeypatch: pytest.MonkeyPatch,
    token_budget: int,
) -> None:
    monkeypatch.setattr(get_settings(), "RETRIEVAL_CONTEXT_TOKEN_BUDGET", token_budget)
    reranker = Mock()
    reranker.rerank.side_effect = lambda *, query, documents: [
        {"a excerpt 1": 0.9, "a excerpt 4": 0.8}.get(text, -0.2) for text in documents
    ]
    monkeypatch.setattr("src.utils.vector_store.tools.get_reranker", lambda: reranker)
    node = RetrievalNode(retriever=store, llm_provider=lambda: None)
    node.top_k = 1
    node.max_query_variants = 1
    node.candidate_multiplier = 8
    state = AgentState(
        current_intent="query_document", requires_retrieval=True, retrieval_query="pendaftaran"
    )

    update = await node.run(state)

    assert "error" not in update
    if token_budget == 8192:
        expected = ["a:chunk:0", "a:chunk:1", "a:chunk:2"]
    elif token_budget == 4:
        expected = ["a:chunk:1"]
    else:
        expected = []
        assert update["response_confidence"] == 0.0
        assert update["retrieval_warning"] is not None
    assert [chunk["chunk_id"] for chunk in update["retrieved_chunks"]] == expected
    if token_budget == 8192:
        assert update["retrieved_chunks"][1]["chunk_index"] == 1
        assert update["retrieved_chunks"][1]["reranker_score"] == 0.9
    elif token_budget == 4:
        assert update["retrieved_chunks"][0]["chunk_index"] == 1
        assert update["retrieved_chunks"][0]["reranker_score"] == 0.9
    reranker.rerank.assert_called_once()
    assert len(reranker.rerank.call_args.kwargs["documents"]) == 8


async def test_unit_contiguous_windows_keep_reading_order_per_span_and_avoid_double_overfetch(
    store: VectorStoreTools,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.response_generation import CitationBuilder, ResponseContextBuilder

    limits_seen: list[int] = []
    orig_query_points = store._query_points

    def spy_query_points(**kwargs):
        limits_seen.append(kwargs["limit"])
        return orig_query_points(**kwargs)

    monkeypatch.setattr(store, "_query_points", spy_query_points)
    await store.search_many(["tes"], top_k=6, rerank=False)
    assert limits_seen == [6]

    reranker = Mock()
    reranker.rerank.side_effect = lambda *, query, documents: [
        {"a excerpt 2": 0.95, "b excerpt 1": 0.85, "a excerpt 1": 0.80}.get(text, -0.5)
        for text in documents
    ]
    monkeypatch.setattr("src.utils.vector_store.tools.get_reranker", lambda: reranker)
    node = RetrievalNode(retriever=store, llm_provider=lambda: None)
    node.top_k = 3
    node.max_query_variants = 1
    node.candidate_multiplier = 3

    update = await node.run(
        AgentState(
            current_intent="query_document", requires_retrieval=True, retrieval_query="pendaftaran"
        )
    )
    expected_ids = [
        "a:chunk:0",
        "a:chunk:1",
        "a:chunk:2",
        "a:chunk:3",
        "b:chunk:0",
        "b:chunk:1",
    ]
    assert [c["chunk_id"] for c in update["retrieved_chunks"]] == expected_ids

    cited = CitationBuilder(limit=3).with_citation_ids(update["retrieved_chunks"])
    assert [c["chunk_id"] for c in cited] == expected_ids
    context_lines = ResponseContextBuilder(top_k=3)._build_retrieval_context(cited)
    assert "a excerpt 0" in context_lines[1]
    assert "a excerpt 1" in context_lines[2]
    assert "a excerpt 2" in context_lines[3]
    assert "a excerpt 3" in context_lines[4]


async def test_unit_retrieval_does_not_expand_similarity_strategy(
    store: VectorStoreTools,
) -> None:
    store.retrieval_strategy = "similarity"
    node = RetrievalNode(retriever=store, llm_provider=lambda: None)
    node.top_k = 1
    node.max_query_variants = 1

    update = await node.run(
        AgentState(
            current_intent="query_document", requires_retrieval=True, retrieval_query="pendaftaran"
        )
    )

    assert "error" not in update
    assert len(update["retrieved_chunks"]) == 1
    assert "origin" not in update["retrieved_chunks"][0]


@pytest.mark.parametrize("token_budget", [8192, 4, 1])
async def test_unit_retrieval_expands_neighbors_and_respects_budget_for_rrf(
    store: VectorStoreTools,
    monkeypatch: pytest.MonkeyPatch,
    token_budget: int,
) -> None:
    store.retrieval_strategy = "rrf"
    monkeypatch.setattr(get_settings(), "RETRIEVAL_CONTEXT_TOKEN_BUDGET", token_budget)
    monkeypatch.setattr(
        store,
        "_search_one",
        AsyncMock(
            return_value=[
                {
                    "chunk_id": "a:chunk:1",
                    "document_id": "a",
                    "chunk_index": 1,
                    "text": "a excerpt 1",
                    "filename": "a.pdf",
                    "score": 0.032,
                    "final_score": 0.032,
                    "rrf_score": 0.032,
                }
            ]
        ),
    )
    node = RetrievalNode(retriever=store, llm_provider=lambda: None)
    node.top_k = 1
    node.max_query_variants = 1

    update = await node.run(
        AgentState(
            current_intent="query_document", requires_retrieval=True, retrieval_query="a excerpt 1"
        )
    )

    assert "error" not in update
    if token_budget == 8192:
        assert [c["chunk_id"] for c in update["retrieved_chunks"]] == [
            "a:chunk:0",
            "a:chunk:1",
            "a:chunk:2",
        ]
        assert update["retrieved_chunks"][0]["origin"] == "neighbor"
        assert update["retrieved_chunks"][1]["seed_rank"] == 1
        assert update["retrieved_chunks"][2]["origin"] == "neighbor"
    elif token_budget == 4:
        assert [c["chunk_id"] for c in update["retrieved_chunks"]] == ["a:chunk:1"]
        assert update["retrieved_chunks"][0]["seed_rank"] == 1
    else:
        assert update["retrieved_chunks"] == []
        assert update["response_confidence"] == 0.0
        assert update["retrieval_warning"] is not None


async def test_unit_reranker_and_context_include_section_breadcrumb_when_present(
    store: VectorStoreTools,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.response_generation import CitationBuilder, ResponseContextBuilder

    store.client.set_payload(
        "neighbors",
        payload={"breadcrumb": "BAB IV > 4.2 Kurikulum > Pilihan 2"},
        points=[1],
    )
    seen_documents: list[str] = []
    reranker = Mock()

    def fake_rerank(*, query: str, documents: list[str]) -> list[float]:
        seen_documents.extend(documents)
        return [
            0.95 if doc.startswith("[BAB IV > 4.2 Kurikulum > Pilihan 2]\n") else -0.5
            for doc in documents
        ]

    reranker.rerank.side_effect = fake_rerank
    monkeypatch.setattr("src.utils.vector_store.tools.get_reranker", lambda: reranker)

    candidates = (await store.search_many(["pilihan 2"], top_k=8, rerank=False))[0]
    ranked = await store.rank_candidates("Apa saja yang ada di Pilihan 2?", candidates)
    assert len(ranked) == 1
    assert ranked[0]["chunk_id"] == "a:chunk:1"
    assert ranked[0]["text"] == "a excerpt 1"
    assert ranked[0]["breadcrumb"] == "BAB IV > 4.2 Kurikulum > Pilihan 2"
    assert "[BAB IV > 4.2 Kurikulum > Pilihan 2]\na excerpt 1" in seen_documents
    assert "a excerpt 0" in seen_documents

    cited = CitationBuilder(limit=1).with_citation_ids(ranked)
    context_lines = ResponseContextBuilder(top_k=1)._build_retrieval_context(cited)
    assert context_lines[1].startswith("[1] a.pdf")
    assert ":: BAB IV > 4.2 Kurikulum > Pilihan 2 (" in context_lines[1]


async def test_unit_reranker_prunes_tail_below_floor_and_relative_cutoff_with_top_one_fallback(
    store: VectorStoreTools,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reranker = Mock()
    monkeypatch.setattr("src.utils.vector_store.tools.get_reranker", lambda: reranker)
    candidates = [{"chunk_id": f"a:chunk:{i}", "text": f"doc {i}", "score": 0.5} for i in range(5)]

    reranker.rerank.return_value = [0.90, 0.30, 0.18, 0.05, -0.20]
    ranked = await store.rank_candidates("aturan", candidates)
    assert [chunk["chunk_id"] for chunk in ranked] == ["a:chunk:0", "a:chunk:1"]

    reranker.rerank.return_value = [0.06, 0.02, -0.10]
    low_positive = await store.rank_candidates("aturan", candidates[:3])
    assert [chunk["chunk_id"] for chunk in low_positive] == ["a:chunk:0"]

    reranker.rerank.return_value = [-0.10, 0.0]
    assert await store.rank_candidates("aturan", candidates[:2]) == []


def test_unit_context_builder_marks_neighbor_excerpts_as_adjacent_continuation() -> None:
    from src.services.response_generation import CitationBuilder, ResponseContextBuilder

    chunks = [
        {
            "chunk_id": "a:chunk:0",
            "document_id": "a",
            "chunk_index": 0,
            "filename": "a.pdf",
            "text": "Neighbor before",
            "origin": "neighbor",
            "neighbor_of": "a:chunk:1",
            "score": 0.88,
            "final_score": 0.88,
        },
        {
            "chunk_id": "a:chunk:1",
            "document_id": "a",
            "chunk_index": 1,
            "filename": "a.pdf",
            "text": "Primary seed",
            "score": 0.88,
            "final_score": 0.88,
        },
    ]
    cited = CitationBuilder(limit=1).with_citation_ids(chunks)
    lines = ResponseContextBuilder(top_k=1)._build_retrieval_context(cited)

    assert "[1] a.pdf (adjacent context - continuation only)" in lines[1]
    assert "[2] a.pdf (score: 0.88)" in lines[2]


async def test_unit_neighbors_skip_scroll_when_adjacent_positions_already_present(
    store: VectorStoreTools,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """expand_neighbors skips Qdrant scroll when all adjacent positions are already present."""
    scroll = Mock()
    monkeypatch.setattr(store.client, "scroll", scroll)
    results = [
        {"chunk_id": "a:chunk:1", "document_id": "a", "chunk_index": 1, "score": 0.9},
        {
            "chunk_id": "a:chunk:0",
            "document_id": "a",
            "chunk_index": 0,
            "origin": "neighbor",
            "neighbor_of": "a:chunk:1",
            "score": 0.9,
        },
        {
            "chunk_id": "a:chunk:2",
            "document_id": "a",
            "chunk_index": 2,
            "origin": "neighbor",
            "neighbor_of": "a:chunk:1",
            "score": 0.9,
        },
    ]

    assert await store.expand_neighbors(results) == results
    scroll.assert_not_called()


async def test_unit_neighbors_exclude_already_present_positions_from_scroll_filter(
    store: VectorStoreTools,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Adjacent seeds exclude each other's positions from the Qdrant scroll filter."""
    captured_filters: list[Any] = []
    orig_scroll = store.client.scroll

    def spy_scroll(**kwargs: Any) -> Any:
        captured_filters.append(kwargs["scroll_filter"])
        return orig_scroll(**kwargs)

    monkeypatch.setattr(store.client, "scroll", spy_scroll)
    seeds = [
        {"chunk_id": "a:chunk:1", "document_id": "a", "chunk_index": 1, "score": 0.9},
        {"chunk_id": "a:chunk:2", "document_id": "a", "chunk_index": 2, "score": 0.8},
    ]

    expanded = await store.expand_neighbors(seeds)

    assert [chunk["chunk_id"] for chunk in expanded[2:]] == ["a:chunk:0", "a:chunk:3"]
    assert len(captured_filters) == 1
    doc_filter = captured_filters[0].should[0]
    chunk_index_condition = doc_filter.must[1]
    assert chunk_index_condition.match.any == [0, 3]
