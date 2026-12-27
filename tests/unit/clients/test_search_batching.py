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

from src.clients.redis import RedisCache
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

    def __init__(self) -> None:
        self.collection_exists_calls = 0
        self.get_collection_calls = 0

    def collection_exists(self, name: str) -> bool:
        self.collection_exists_calls += 1
        return True

    def get_collection(self, name: str) -> Any:
        self.get_collection_calls += 1
        params = SimpleNamespace(vectors=SimpleNamespace(size=2), sparse_vectors=None)
        return SimpleNamespace(config=SimpleNamespace(params=params))

    def update_collection(self, **kwargs: Any) -> None:
        return None

    def query_points(self, **kwargs: Any) -> Any:
        point = SimpleNamespace(
            id="c1", score=0.9, payload={"chunk_id": "c1", "text": "beban studi"}
        )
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


async def test_unit_search_many_cache_hit_skips_embeddings_and_metadata(
    tools: tuple[VectorStoreTools, _FakeEmbeddings],
) -> None:
    """A fully cached search_many returns without calling the embedding API or Qdrant."""
    store, embeddings = tools
    queries = ["pembayaran dpp", "syarat perwalian"]

    first = await store.search_many(queries, top_k=3)
    assert len(embeddings.batches) == 1
    meta_calls_after_first = (
        store.client.collection_exists_calls,  # type: ignore[attr-defined]
        store.client.get_collection_calls,  # type: ignore[attr-defined]
    )

    second = await store.search_many(queries, top_k=3)

    assert second == first
    assert len(embeddings.batches) == 1
    assert (
        store.client.collection_exists_calls,  # type: ignore[attr-defined]
        store.client.get_collection_calls,  # type: ignore[attr-defined]
    ) == meta_calls_after_first


async def test_unit_search_many_partial_cache_hit_embeds_only_misses(
    tools: tuple[VectorStoreTools, _FakeEmbeddings],
) -> None:
    """Only uncached query variants are sent to the embedding API."""
    store, embeddings = tools

    await store.search_many(["pembayaran dpp"], top_k=3)
    await store.search_many(["pembayaran dpp", "syarat perwalian"], top_k=3)

    assert embeddings.batches == [["pembayaran dpp"], ["syarat perwalian"]]


async def test_unit_search_similar_cache_hit_skips_embedding(
    tools: tuple[VectorStoreTools, _FakeEmbeddings],
) -> None:
    """A cached search_similar returns without calling aembed_query."""
    store, embeddings = tools

    first = await store.search_similar("beban sks", top_k=3)
    second = await store.search_similar("beban sks", top_k=3)

    assert second == first
    assert embeddings.single == ["beban sks"]


async def test_unit_collection_verification_is_not_repeated_across_searches(
    tools: tuple[VectorStoreTools, _FakeEmbeddings],
) -> None:
    """Verified collection metadata is reused across uncached searches."""
    store, _ = tools

    await store.search_many(["query pertama"], top_k=3)
    exists_after_first = store.client.collection_exists_calls  # type: ignore[attr-defined]
    info_after_first = store.client.get_collection_calls  # type: ignore[attr-defined]

    await store.search_many(["query kedua"], top_k=3)

    assert store.client.collection_exists_calls == exists_after_first  # type: ignore[attr-defined]
    assert store.client.get_collection_calls == info_after_first  # type: ignore[attr-defined]


def test_unit_bm25_embedder_is_shared_across_vector_store_instances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warm-up on one VectorStoreTools instance populates the shared BM25 encoder."""
    created: list[object] = []

    class _FakeSparseTextEmbedding:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            created.append(self)

    import sys
    import types

    fake_sparse = types.ModuleType("fastembed.sparse")
    fake_sparse.SparseTextEmbedding = _FakeSparseTextEmbedding  # type: ignore[attr-defined]
    fake_fastembed = types.ModuleType("fastembed")
    fake_fastembed.sparse = fake_sparse  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", fake_fastembed)
    monkeypatch.setitem(sys.modules, "fastembed.sparse", fake_sparse)

    from src.utils.vector_store import bm25

    monkeypatch.setattr(bm25, "_BM25_EMBEDDERS", {}, raising=False)

    first = VectorStoreTools(client=_FakeQdrant(), cache=_FakeCache())
    second = VectorStoreTools(client=_FakeQdrant(), cache=_FakeCache())

    assert first._get_bm25_text_embedder() is second._get_bm25_text_embedder()
    assert len(created) == 1


def test_unit_bm25_embedder_uses_fastembed_cache_dir_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FASTEMBED_CACHE_DIR from settings is forwarded to SparseTextEmbedding."""
    import sys
    import types
    from pathlib import Path

    captured: list[dict[str, Any]] = []

    class _FakeSparseTextEmbedding:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)

    fake_sparse = types.ModuleType("fastembed.sparse")
    fake_sparse.SparseTextEmbedding = _FakeSparseTextEmbedding  # type: ignore[attr-defined]
    fake_fastembed = types.ModuleType("fastembed")
    fake_fastembed.sparse = fake_sparse  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", fake_fastembed)
    monkeypatch.setitem(sys.modules, "fastembed.sparse", fake_sparse)

    from src.config.settings import Settings
    from src.utils.vector_store import bm25

    monkeypatch.setattr(bm25, "_BM25_EMBEDDERS", {}, raising=False)
    monkeypatch.setattr(
        bm25,
        "get_settings",
        lambda: Settings(FASTEMBED_CACHE_DIR=Path("fastembed_cache")),
    )

    store = VectorStoreTools(client=_FakeQdrant(), cache=_FakeCache())
    store._get_bm25_text_embedder()

    assert captured[0]["cache_dir"] == "fastembed_cache"
    assert Settings(FASTEMBED_CACHE_DIR="   ").FASTEMBED_CACHE_DIR is None


async def test_unit_disabled_redis_cache_skips_cache_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disabled RedisCache skips revision lookups, reads, and writes in both search methods."""
    embeddings = _FakeEmbeddings()
    monkeypatch.setattr("src.utils.vector_store.tools.get_embeddings", lambda: embeddings)
    cache = RedisCache(redis_url=None, key_prefix="test", default_ttl_seconds=60)
    assert cache.enabled is False

    revision_calls = 0

    def fail_revision(*args: Any, **kwargs: Any) -> Any:
        nonlocal revision_calls
        revision_calls += 1
        return "rev"

    monkeypatch.setattr("src.utils.vector_store.search.search_cache_revision", fail_revision)
    for method in ("get_json", "get_many_json", "set_json", "set_many_json"):
        monkeypatch.setattr(cache, method, Mock(side_effect=AssertionError(f"{method} called")))

    store = VectorStoreTools(client=_FakeQdrant(), cache=cache)
    store.retrieval_strategy = "similarity"

    single = await store.search_similar("beban sks", top_k=3)
    many = await store.search_many(["pembayaran dpp", "syarat perwalian"], top_k=3)

    assert revision_calls == 0
    assert single[0]["chunk_id"] == "c1"
    assert len(many) == 2
    assert all(result[0]["chunk_id"] == "c1" for result in many)


async def test_unit_enabled_redis_cache_uses_batched_get_and_set_in_search_many(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enabled RedisCache uses get_many_json and set_many_json instead of per-key loops."""
    embeddings = _FakeEmbeddings()
    monkeypatch.setattr("src.utils.vector_store.tools.get_embeddings", lambda: embeddings)

    class _FakeRedisClient:
        def __init__(self) -> None:
            self.data: dict[str, str] = {}

        def get(self, key: str) -> str | None:
            return self.data.get(key)

        def mget(self, keys: list[str]) -> list[str | None]:
            return [self.data.get(key) for key in keys]

        def pipeline(self, transaction: bool = False) -> Any:
            data = self.data

            class _Pipe:
                def __init__(self) -> None:
                    self.ops: list[tuple[str, str]] = []

                def set(self, key: str, val: str) -> None:
                    self.ops.append((key, val))

                def setex(self, key: str, expiry: int, val: str) -> None:
                    self.ops.append((key, val))

                def execute(self) -> None:
                    for key, val in self.ops:
                        data[key] = val

            return _Pipe()

    cache = RedisCache(redis_url=None, key_prefix="test", default_ttl_seconds=60)
    cache.client = _FakeRedisClient()  # type: ignore[assignment]
    assert cache.enabled is True

    get_many_spy = Mock(wraps=cache.get_many_json)
    set_many_spy = Mock(wraps=cache.set_many_json)
    get_json_spy = Mock(wraps=cache.get_json)
    set_json_spy = Mock(wraps=cache.set_json)
    monkeypatch.setattr(cache, "get_many_json", get_many_spy)
    monkeypatch.setattr(cache, "set_many_json", set_many_spy)
    monkeypatch.setattr(cache, "get_json", get_json_spy)
    monkeypatch.setattr(cache, "set_json", set_json_spy)

    store = VectorStoreTools(client=_FakeQdrant(), cache=cache)
    store.retrieval_strategy = "similarity"

    queries = ["pembayaran dpp", "syarat perwalian"]
    first = await store.search_many(queries, top_k=3)
    second = await store.search_many(queries, top_k=3)

    assert second == first
    assert get_many_spy.call_count == 2
    assert len(get_many_spy.call_args_list[0].args[0]) == 2
    assert set_many_spy.call_count == 1
    assert len(set_many_spy.call_args.args[0]) == 2
    # Only search_revision should use single-key get_json; search results use get_many/set_many.
    assert [call.args[0] for call in get_json_spy.call_args_list] == [
        "search_revision",
        "search_revision",
    ]
    set_json_spy.assert_not_called()
    assert embeddings.batches == [queries]
