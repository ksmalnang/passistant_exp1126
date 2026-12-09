"""Unit tests for document-scoped chunk CRUD service."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from qdrant_client.http.models import PointStruct, SparseVector

from src.services.chunk_management import (
    ChunkConflictError,
    ChunkManagementService,
    ChunkNotFoundError,
    DocumentNotFoundError,
)
from src.services.document_locks import DocumentLockedError, DocumentLockRegistry


class _FakeEmbeddings:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[0.1, 0.2, 0.3] for _ in texts]


class _RecordingCache:
    def __init__(self) -> None:
        self.prefixes: list[str] = []

    def set_json(self, *args: Any, **kwargs: Any) -> bool:
        return True

    def delete_prefix(self, prefix: str) -> None:
        self.prefixes.append(prefix)


class _InMemoryChunkVectorStore:
    def __init__(self, *, bm25_enabled: bool = True) -> None:
        self.points: dict[Any, PointStruct] = {}
        self.embeddings = _FakeEmbeddings()
        self.bm25_enabled = bm25_enabled
        self.bm25_vector_name = "bm25"
        self.upsert_calls = 0
        self.overwrite_payload_calls = 0
        self.ensured_sizes: list[int] = []

    def seed(self, point_id: str, payload: dict[str, Any]) -> None:
        self.points[point_id] = PointStruct(id=point_id, vector=[0.0, 0.0, 0.0], payload=payload)

    def _get_embeddings(self) -> _FakeEmbeddings:
        return self.embeddings

    def _ensure_collection_for_vector_size(self, vector_size: int) -> None:
        self.ensured_sizes.append(vector_size)

    def _supports_bm25_vectors(self) -> bool:
        return self.bm25_enabled

    def _build_bm25_vector(self, text: str) -> SparseVector | None:
        return SparseVector(indices=[1, 2], values=[1.0, 0.5]) if text.strip() else None

    def list_document_points(self, document_id: str) -> list[Any]:
        return [
            SimpleNamespace(id=point.id, payload=dict(point.payload or {}))
            for point in self.points.values()
            if (point.payload or {}).get("document_id") == document_id
        ]

    def get_document_chunk_points(self, document_id: str, chunk_id: str) -> list[Any]:
        return [
            SimpleNamespace(id=point.id, payload=dict(point.payload or {}))
            for point in self.points.values()
            if (point.payload or {}).get("document_id") == document_id
            and (point.payload or {}).get("chunk_id") == chunk_id
        ]

    def upsert_point(self, point: PointStruct) -> None:
        self.upsert_calls += 1
        self.points[point.id] = point

    def overwrite_point_payload(self, point_id: Any, payload: dict[str, Any]) -> None:
        self.overwrite_payload_calls += 1
        existing = self.points[point_id]
        self.points[point_id] = PointStruct(
            id=point_id,
            vector=existing.vector,
            payload=dict(payload),
        )

    def delete_points(self, point_ids: list[Any]) -> None:
        for point_id in point_ids:
            self.points.pop(point_id, None)


def _sample_payload(
    *,
    document_id: str = "doc-1",
    chunk_index: int = 0,
    text: str = "Cuti akademik maksimal dua semester.",
    pages: list[int] | None = None,
    breadcrumb: str | None = "BAB II > Cuti",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "chunk_id": f"{document_id}:chunk:{chunk_index}",
        "document_id": document_id,
        "filename": "handbook.pdf",
        "doc_title": "Academic Handbook",
        "document_type": "policy",
        "chunk_type": "chunk",
        "chunk_index": chunk_index,
        "text": text,
        "start_char": 0,
        "end_char": len(text),
        "token_count": 7,
        "source_locations": [{"page": page} for page in (pages or [1])],
    }
    if breadcrumb is not None:
        payload["breadcrumb"] = breadcrumb
    return payload


def _make_service(
    *,
    bm25_enabled: bool = True,
) -> tuple[
    ChunkManagementService,
    _InMemoryChunkVectorStore,
    _RecordingCache,
    DocumentLockRegistry,
    Mock,
]:
    vs = _InMemoryChunkVectorStore(bm25_enabled=bm25_enabled)
    cache = _RecordingCache()
    locks = DocumentLockRegistry()
    graph = Mock()
    graph.index_chunks.return_value = []
    service = ChunkManagementService(
        vector_store=vs,
        cache=cache,
        locks=locks,
        graph_indexer=graph,
    )
    return service, vs, cache, locks, graph


def test_list_chunks_orders_paginates_and_filters_by_page() -> None:
    service, vs, _, _, _ = _make_service()
    vs.seed("pt-2", _sample_payload(chunk_index=2, text="Chunk 2", pages=[3]))
    vs.seed("pt-0", _sample_payload(chunk_index=0, text="Chunk 0", pages=[1]))
    vs.seed("pt-1", _sample_payload(chunk_index=1, text="Chunk 1", pages=[1, 2]))

    page = service.list_chunks("doc-1", limit=2, offset=1)
    assert page.total == 3
    assert page.filename == "handbook.pdf"
    assert [c.chunk_index for c in page.chunks] == [1, 2]

    filtered = service.list_chunks("doc-1", page=2)
    assert filtered.total == 1
    assert filtered.chunks[0].chunk_id == "doc-1:chunk:1"

    empty_page = service.list_chunks("doc-1", page=99)
    assert empty_page.total == 0
    assert empty_page.chunks == []

    with pytest.raises(DocumentNotFoundError):
        service.list_chunks("missing-doc")


def test_get_chunk_returns_record_or_raises_not_found() -> None:
    service, vs, _, _, _ = _make_service()
    vs.seed("pt-0", _sample_payload(chunk_index=0, pages=[2, 4]))

    record = service.get_chunk("doc-1", "doc-1:chunk:0")
    assert record.chunk_id == "doc-1:chunk:0"
    assert record.pages == [2, 4]
    assert record.breadcrumb == "BAB II > Cuti"

    with pytest.raises(ChunkNotFoundError):
        service.get_chunk("doc-1", "doc-1:chunk:99")


async def test_create_chunk_inherits_metadata_embeds_and_syncs_graph() -> None:
    service, vs, cache, _, graph = _make_service(bm25_enabled=True)
    vs.seed("pt-0", _sample_payload(chunk_index=0))

    created = await service.create_chunk(
        "doc-1",
        text="Batas maksimal SKS adalah 24 SKS.",
        pages=[5, 3, 5],
        breadcrumb="BAB III > Beban Studi",
    )

    assert created.chunk_id == "doc-1:chunk:1"
    assert created.chunk_index == 1
    assert created.filename == "handbook.pdf"
    assert created.doc_title == "Academic Handbook"
    assert created.document_type == "policy"
    assert created.pages == [3, 5]
    assert created.source_locations == [{"page": 3}, {"page": 5}]
    assert created.start_char is None
    assert created.end_char is None
    assert created.token_count is not None and created.token_count > 0

    assert vs.embeddings.calls == [["BAB III > Beban Studi\nBatas maksimal SKS adalah 24 SKS."]]
    assert vs.ensured_sizes == [3]
    stored = next(p for p in vs.points.values() if p.payload["chunk_id"] == "doc-1:chunk:1")
    assert isinstance(stored.vector, dict)
    assert "" in stored.vector and "bm25" in stored.vector
    assert "search:" in cache.prefixes
    assert "doc:doc-1:" in cache.prefixes
    graph.index_chunks.assert_called_once()


async def test_create_chunk_rejects_missing_document_duplicate_index_and_lock() -> None:
    service, vs, _, locks, _ = _make_service()

    with pytest.raises(DocumentNotFoundError):
        await service.create_chunk("unknown", text="Hello")

    vs.seed("pt-0", _sample_payload(chunk_index=0))
    with pytest.raises(ChunkConflictError):
        await service.create_chunk("doc-1", text="Duplicate index", chunk_index=0)

    with locks.hold("doc-1") as acquired:
        assert acquired is True
        with pytest.raises(DocumentLockedError):
            await service.create_chunk("doc-1", text="Locked")


async def test_update_chunk_metadata_only_skips_reembedding() -> None:
    service, vs, cache, _, graph = _make_service()
    vs.seed("pt-0", _sample_payload(chunk_index=0, pages=[1]))

    updated = await service.update_chunk("doc-1", "doc-1:chunk:0", pages=[4, 2], chunk_index=3)

    assert updated.chunk_id == "doc-1:chunk:0"
    assert updated.chunk_index == 3
    assert updated.pages == [2, 4]
    assert updated.start_char == 0
    assert vs.embeddings.calls == []
    assert vs.upsert_calls == 0
    assert vs.overwrite_payload_calls == 1
    assert "search:" in cache.prefixes
    assert "doc:doc-1:" in cache.prefixes
    graph.index_chunks.assert_called_once()


async def test_update_chunk_text_and_breadcrumb_reembeds_and_clears_offsets() -> None:
    service, vs, _, _, graph = _make_service()
    vs.seed("pt-0", _sample_payload(chunk_index=0, breadcrumb="Old Heading"))

    updated = await service.update_chunk(
        "doc-1",
        "doc-1:chunk:0",
        text="Aturan baru kelulusan.",
        breadcrumb=None,
    )

    assert updated.text == "Aturan baru kelulusan."
    assert updated.breadcrumb is None
    assert updated.start_char is None
    assert updated.end_char is None
    assert vs.embeddings.calls == [["Aturan baru kelulusan."]]
    assert vs.upsert_calls == 1
    assert "breadcrumb" not in (vs.points["pt-0"].payload or {})
    graph.index_chunks.assert_called_once()


async def test_update_chunk_detects_index_conflict_and_tolerates_graph_failure() -> None:
    service, vs, _, _, graph = _make_service()
    vs.seed("pt-0", _sample_payload(chunk_index=0))
    vs.seed("pt-1", _sample_payload(chunk_index=1))

    with pytest.raises(ChunkConflictError):
        await service.update_chunk("doc-1", "doc-1:chunk:0", chunk_index=1)

    graph.index_chunks.side_effect = ConnectionError("Neo4j offline")
    updated = await service.update_chunk("doc-1", "doc-1:chunk:0", pages=[7])
    assert updated.pages == [7]


def test_delete_chunk_syncs_chunk_or_document_in_graph() -> None:
    service, vs, cache, _, graph = _make_service()
    vs.seed("pt-0", _sample_payload(chunk_index=0))
    vs.seed("pt-1", _sample_payload(chunk_index=1))

    first = service.delete_chunk("doc-1", "doc-1:chunk:0")
    assert first.remaining_chunks == 1
    graph.delete_chunk.assert_called_once_with("doc-1:chunk:0")
    graph.delete_document.assert_not_called()
    assert "search:" in cache.prefixes
    assert "doc:doc-1:" in cache.prefixes

    graph.delete_document.side_effect = ConnectionError("Neo4j offline")
    last = service.delete_chunk("doc-1", "doc-1:chunk:1")
    assert last.remaining_chunks == 0
    graph.delete_document.assert_called_once_with("doc-1")
    assert vs.points == {}


def test_delete_chunk_errors_on_missing_or_locked() -> None:
    service, vs, _, locks, _ = _make_service()

    with pytest.raises(DocumentNotFoundError):
        service.delete_chunk("missing", "missing:chunk:0")

    vs.seed("pt-0", _sample_payload(chunk_index=0))
    with pytest.raises(ChunkNotFoundError):
        service.delete_chunk("doc-1", "doc-1:chunk:99")

    with locks.hold("doc-1") as acquired:
        assert acquired is True
        with pytest.raises(DocumentLockedError):
            service.delete_chunk("doc-1", "doc-1:chunk:0")
