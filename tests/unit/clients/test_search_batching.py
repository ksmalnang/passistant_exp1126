"""Unit tests for batched query-variant retrieval."""

import asyncio
from contextlib import closing
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage
from qdrant_client import QdrantClient, models
from redis.exceptions import RedisError

from src.config import get_settings
from src.services.document_deletion import DocumentDeletionService
from src.services.ocr_cache import OCRCache
from src.utils.nodes.retrieval import RetrievalNode
from src.utils.state import AgentState
from src.utils.vector_store import VectorStoreTools


class _FakeEmbeddings:
    """Embeddings double that records batched and single query calls."""

    def __init__(self) -> None:
        self.batches: list[list[str]] = []
        self.single: list[str] = []

    async def aembed_query(self, text: str) -> list[float]:
        self.single.append(text)
        return [0.1, 0.2]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        return [[0.1, 0.2] for _ in texts]


class _FakeCache:
    """Redis cache double backed by a dict."""

    def __init__(self) -> None:
        self.stored: dict[str, Any] = {}

    def get_json(self, key: str, *, raise_on_error: bool = False) -> Any | None:
        return self.stored.get(key)

    def set_json(self, key: str, value: Any, ttl_seconds: int | None = None) -> bool:
        self.stored[key] = value
        return True

    def delete_prefix(self, prefix: str) -> None:
        for key in list(self.stored):
            if key.startswith(prefix):
                del self.stored[key]


class _FakeQdrant:
    """Minimal Qdrant client double covering the dense retrieval path."""

    def collection_exists(self, name: str) -> bool:
        return True

    def get_collection(self, name: str) -> Any:
        params = SimpleNamespace(vectors=SimpleNamespace(size=2), sparse_vectors=None)
        return SimpleNamespace(config=SimpleNamespace(params=params))

    def update_collection(self, **kwargs: Any) -> None:
        return None

    def query_points(self, **kwargs: Any) -> Any:
        point = SimpleNamespace(id="c1", score=0.9, payload={"chunk_id": "c1", "text": "beban studi"})
        return SimpleNamespace(points=[point])


@pytest.fixture
def tools(monkeypatch: pytest.MonkeyPatch) -> tuple[VectorStoreTools, _FakeEmbeddings]:
    embeddings = _FakeEmbeddings()
    monkeypatch.setattr("src.utils.vector_store.tools.get_embeddings", lambda: embeddings)
    store = VectorStoreTools(client=_FakeQdrant(), cache=_FakeCache())
    store.retrieval_strategy = "similarity"
    return store, embeddings


async def test_unit_search_many_embeds_all_variants_once(
    tools: tuple[VectorStoreTools, _FakeEmbeddings],
) -> None:
    """Three query variants cost one embedding request and return three rankings."""
    store, embeddings = tools
    queries = ["pembayaran dpp", "syarat perwalian", "dpp perwalian"]

    results = await store.search_many(queries, top_k=3)

    assert embeddings.batches == [queries]
    assert embeddings.single == []
    assert len(results) == 3
    assert all(result[0]["chunk_id"] == "c1" for result in results)


async def test_unit_search_similar_still_embeds_one_query(
    tools: tuple[VectorStoreTools, _FakeEmbeddings],
) -> None:
    """Single-query retrieval keeps using the query embedding endpoint."""
    store, embeddings = tools

    results = await store.search_similar("beban sks", top_k=3)

    assert embeddings.single == ["beban sks"]
    assert embeddings.batches == []
    assert results[0]["chunk_id"] == "c1"


@pytest.mark.parametrize("batched", [False, True])
async def test_deleted_document_stays_out_of_search_and_follow_up(tmp_path, monkeypatch, batched):
    embeddings = _FakeEmbeddings()
    monkeypatch.setattr("src.utils.vector_store.tools.get_embeddings", lambda: embeddings)
    monkeypatch.setattr(get_settings(), "GRAPH_RAG_ENABLED", False)
    cache = _FakeCache()
    fetched, resume = asyncio.Event(), asyncio.Event()

    with closing(QdrantClient(location=":memory:")) as client:
        store = VectorStoreTools(client=client, cache=cache)
        store.retrieval_strategy = "similarity"
        client.create_collection(
            store.collection_name,
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
            sparse_vectors_config=store._build_bm25_vectors_config(),
        )
        payload = {
            "document_id": "doc-1",
            "chunk_id": "doc-1:chunk:0",
            "filename": "policy.pdf",
            "text": "Previous policy.",
        }
        client.upsert(
            store.collection_name, [models.PointStruct(id=1, vector=[0.1, 0.2], payload=payload)]
        )
        deletion = DocumentDeletionService(
            vector_store=store, ocr_cache=OCRCache(tmp_path), cache=cache, graph_indexer=Mock()
        )

        async def search():
            if batched:
                return (await store.search_many(["syarat cuti"]))[0]
            return await store.search_similar("syarat cuti")

        previous = await search()
        assert await store.retain_current_chunks(previous) == previous
        cache.delete_prefix("search:")
        original = store._search_one

        async def pause_before_cache_write(*args, **kwargs):
            results = await original(*args, **kwargs)
            fetched.set()
            await resume.wait()
            return results

        with monkeypatch.context() as patched:
            patched.setattr(store, "_search_one", pause_before_cache_write)
            pending = asyncio.create_task(search())
            try:
                await asyncio.wait_for(fetched.wait(), 5)
                assert deletion.delete_documents("policy.pdf", keep_files=True) == ["doc-1"]
            finally:
                resume.set()
                await asyncio.wait_for(pending, 5)

        read = cache.get_json

        def read_with_revision_outage(key, *, raise_on_error=False):
            if key == "search_revision":
                if raise_on_error:
                    raise RedisError("Revision read timed out")
                return None
            return read(key)

        with monkeypatch.context() as patched:
            patched.setattr(cache, "get_json", read_with_revision_outage)
            assert await search() == []
        later = await search()
        state = AgentState(
            messages=[HumanMessage(content="Kalau yang tadi gimana?")],
            current_intent="query_document",
            requires_retrieval=True,
            retrieval_query="Kalau yang tadi gimana?",
            conversation_evidence=previous,
        )
        follow_up = await RetrievalNode(retriever=store, llm_provider=lambda: None).run(state)

    assert later == []
    assert follow_up["retrieved_chunks"] == []
