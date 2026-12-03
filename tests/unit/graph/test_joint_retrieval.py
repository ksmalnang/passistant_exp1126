"""Exercise candidate retrieval, graph hydration, and joint ranking through the node."""

from contextlib import closing

import pytest
from qdrant_client import QdrantClient, models

from src.config import get_settings
from src.graph.expand import GraphExpander
from src.utils.nodes.retrieval import RetrievalNode
from src.utils.state import AgentState
from src.utils.vector_store import VectorStoreTools
from tests.unit.clients.test_search_batching import _FakeCache, _FakeEmbeddings, _FakeQdrant
from tests.unit.graph.test_expand import _settings, _Store


@pytest.mark.parametrize("graph_score", [0.01, 0.99])
async def test_joint_ranking_competes_on_current_qdrant_text(monkeypatch, graph_score):
    settings = get_settings()
    monkeypatch.setattr(settings, "GRAPH_RAG_ENABLED", False)
    monkeypatch.setattr(settings, "RETRIEVAL_STRATEGY", "reranker")
    monkeypatch.setattr(settings, "RETRIEVAL_TOP_K", 2)
    monkeypatch.setattr(settings, "RETRIEVAL_MAX_QUERY_VARIANTS", 1)
    monkeypatch.setattr("src.utils.vector_store.tools.get_embeddings", lambda: _FakeEmbeddings())

    class GraphStore(_Store):
        def chunks_for_entities(self, **kwargs):
            return [
                {"chunk_id": "graph", "text": "Stale Neo4j text", "entities": ["Cuti"]},
                {"chunk_id": "deleted", "text": "Deleted evidence"},
            ]

    calls = []

    class Reranker:
        def rerank(self, *, query, documents):
            calls.append((query, documents))
            scores = {"Current Qdrant evidence": graph_score}
            return [
                scores[text] if text in scores else 0.8 - int(text[-1]) / 10 for text in documents
            ]

    with closing(QdrantClient(location=":memory:")) as client:
        store = VectorStoreTools(client=client, cache=_FakeCache())
        store.bm25_vectors_enabled = False
        monkeypatch.setattr(store, "_get_reranker", lambda: Reranker())
        client.create_collection(
            store.collection_name,
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )
        client.upsert(
            store.collection_name,
            [
                models.PointStruct(
                    id=i,
                    vector=[0.1 + i / 10, 0.2],
                    payload={
                        "chunk_id": f"c{i}" if i < 4 else "graph",
                        "document_id": "doc",
                        "text": f"Direct {i}" if i < 4 else "Current Qdrant evidence",
                        "filename": "policy.pdf",
                        "source_locations": [{"page": 7}],
                    },
                )
                for i in range(5)
            ],
        )
        node = RetrievalNode(
            retriever=store,
            llm_provider=lambda: None,
            graph_expander=GraphExpander(GraphStore(), _settings(GRAPH_RAG_MAX_EXTRA_CHUNKS=2)),
        )
        result = await node.run(AgentState(requires_retrieval=True, retrieval_query="syarat cuti"))
        assert "error" not in result
        chunks = result["retrieved_chunks"]
        assert len(chunks) == 2
        assert len(calls) == 1
        assert len(calls[0][1]) == 5
        assert calls[0][0] == "syarat cuti"
        assert len(calls[0][1]) == len(set(calls[0][1]))
        assert "Stale Neo4j text" not in calls[0][1]
        assert "Deleted evidence" not in calls[0][1]
        assert (chunks[0]["chunk_id"] == "graph") == (graph_score > 0.8)
        assert all(chunk["source_locations"] == [{"page": 7}] for chunk in chunks)
        assert all("reranker_score" in chunk for chunk in chunks)


async def test_unranked_candidate_cache_cannot_replace_ranked_search(monkeypatch):
    monkeypatch.setattr("src.utils.vector_store.tools.get_embeddings", lambda: _FakeEmbeddings())
    store = VectorStoreTools(client=_FakeQdrant(), cache=_FakeCache())
    store.retrieval_strategy = "reranker"
    calls = []

    class Reranker:
        def rerank(self, *, query, documents):
            calls.append(documents)
            return [0.7] * len(documents)

    monkeypatch.setattr(store, "_get_reranker", lambda: Reranker())
    candidates = await store.search_many(["cuti"], rerank=False)
    assert calls == []
    ranked = await store.search_many(["cuti"])
    assert len(calls) == 1
    assert "reranker_score" not in candidates[0][0]
    assert ranked[0][0]["reranker_score"] == 0.7
