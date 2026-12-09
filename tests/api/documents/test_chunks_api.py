"""HTTP-layer tests for document-scoped chunk CRUD endpoints."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import Mock

import httpx
import pytest

from src.services.chunk_management import ChunkManagementService
from src.services.document_locks import DocumentLockRegistry
from tests.unit.services.test_chunk_management import (
    _InMemoryChunkVectorStore,
    _RecordingCache,
    _sample_payload,
)


@dataclass
class ChunkBackend:
    vector_store: _InMemoryChunkVectorStore
    cache: _RecordingCache
    locks: DocumentLockRegistry
    graph_indexer: Mock


@pytest.fixture
def chunk_backend(monkeypatch: pytest.MonkeyPatch) -> ChunkBackend:
    from src.api.routes import chunks

    vector_store = _InMemoryChunkVectorStore()
    vector_store.seed("pt-0", _sample_payload(chunk_index=0, text="Chunk nol", pages=[1]))
    vector_store.seed(
        "pt-1",
        _sample_payload(chunk_index=1, text="Chunk satu", pages=[2], breadcrumb="BAB II"),
    )
    cache = _RecordingCache()
    locks = DocumentLockRegistry()
    graph_indexer = Mock()
    graph_indexer.index_chunks.return_value = []
    service = ChunkManagementService(
        vector_store=vector_store,
        cache=cache,
        locks=locks,
        graph_indexer=graph_indexer,
    )
    monkeypatch.setattr(chunks, "get_chunk_management_service", lambda: service)
    return ChunkBackend(
        vector_store=vector_store,
        cache=cache,
        locks=locks,
        graph_indexer=graph_indexer,
    )


async def test_read_chunks_endpoints_are_public(
    api_client: httpx.AsyncClient,
    chunk_backend: ChunkBackend,
) -> None:
    del chunk_backend
    listed = await api_client.get("/documents/doc-1/chunks", params={"limit": 1, "offset": 1})
    assert listed.status_code == 200
    body = listed.json()
    assert body["document_id"] == "doc-1"
    assert body["filename"] == "handbook.pdf"
    assert body["total"] == 2
    assert len(body["chunks"]) == 1
    assert body["chunks"][0]["chunk_id"] == "doc-1:chunk:1"

    detail = await api_client.get("/documents/doc-1/chunks/doc-1:chunk:1")
    assert detail.status_code == 200
    assert detail.json()["text"] == "Chunk satu"
    assert detail.json()["pages"] == [2]

    missing_doc = await api_client.get("/documents/unknown/chunks")
    assert missing_doc.status_code == 404

    missing_chunk = await api_client.get("/documents/doc-1/chunks/doc-1:chunk:99")
    assert missing_chunk.status_code == 404


async def test_chunk_mutations_require_admin_key_and_rate_limit(
    app,
    api_client: httpx.AsyncClient,
    chunk_backend: ChunkBackend,
    admin_headers: dict[str, str],
) -> None:
    from src.guardrails.rate_limit import InMemoryRateLimiter

    del chunk_backend
    assert (
        await api_client.post("/documents/doc-1/chunks", json={"text": "New"})
    ).status_code == 403
    assert (
        await api_client.patch("/documents/doc-1/chunks/doc-1:chunk:0", json={"text": "Edit"})
    ).status_code == 403
    assert (await api_client.delete("/documents/doc-1/chunks/doc-1:chunk:0")).status_code == 403

    app.state.rate_limiter = InMemoryRateLimiter(limit=1)
    first = await api_client.post(
        "/documents/doc-1/chunks",
        json={"text": "Allowed once"},
        headers=admin_headers,
    )
    second = await api_client.post(
        "/documents/doc-1/chunks",
        json={"text": "Blocked"},
        headers=admin_headers,
    )
    assert first.status_code == 201
    assert second.status_code == 429


async def test_create_update_delete_chunk_full_lifecycle(
    api_client: httpx.AsyncClient,
    chunk_backend: ChunkBackend,
    admin_headers: dict[str, str],
) -> None:
    created = await api_client.post(
        "/documents/doc-1/chunks",
        json={"text": "Aturan baru", "pages": [4, 2], "breadcrumb": "BAB IV"},
        headers=admin_headers,
    )
    assert created.status_code == 201
    created_body = created.json()
    assert created_body["chunk_id"] == "doc-1:chunk:2"
    assert created_body["chunk_index"] == 2
    assert created_body["pages"] == [2, 4]
    assert created_body["breadcrumb"] == "BAB IV"

    patched = await api_client.patch(
        "/documents/doc-1/chunks/doc-1:chunk:2",
        json={"text": "Aturan revisi", "breadcrumb": None, "pages": [5]},
        headers=admin_headers,
    )
    assert patched.status_code == 200
    patched_body = patched.json()
    assert patched_body["text"] == "Aturan revisi"
    assert patched_body["breadcrumb"] is None
    assert patched_body["pages"] == [5]

    deleted = await api_client.delete(
        "/documents/doc-1/chunks/doc-1:chunk:2",
        headers=admin_headers,
    )
    assert deleted.status_code == 200
    assert deleted.json() == {
        "success": True,
        "document_id": "doc-1",
        "chunk_id": "doc-1:chunk:2",
        "remaining_chunks": 2,
    }
    chunk_backend.graph_indexer.delete_chunk.assert_called_once_with("doc-1:chunk:2")

    after = await api_client.get("/documents/doc-1/chunks/doc-1:chunk:2")
    assert after.status_code == 404


async def test_chunk_mutation_validation_and_conflict_errors(
    api_client: httpx.AsyncClient,
    chunk_backend: ChunkBackend,
    admin_headers: dict[str, str],
) -> None:
    bad_create_payloads = [
        {"text": "   "},
        {"text": "Valid", "pages": []},
        {"text": "Valid", "pages": [0]},
        {"text": "Valid", "chunk_index": -1},
        {"text": "Valid", "unexpected": True},
    ]
    for payload in bad_create_payloads:
        res = await api_client.post("/documents/doc-1/chunks", json=payload, headers=admin_headers)
        assert res.status_code == 422, payload

    bad_patch_payloads = [
        {},
        {"text": None},
        {"text": "   "},
        {"pages": []},
        {"pages": [0]},
        {"chunk_index": None},
        {"extra": "nope"},
    ]
    for payload in bad_patch_payloads:
        res = await api_client.patch(
            "/documents/doc-1/chunks/doc-1:chunk:0",
            json=payload,
            headers=admin_headers,
        )
        assert res.status_code == 422, payload

    missing_create = await api_client.post(
        "/documents/absent/chunks",
        json={"text": "Orphan"},
        headers=admin_headers,
    )
    assert missing_create.status_code == 404

    dup_create = await api_client.post(
        "/documents/doc-1/chunks",
        json={"text": "Duplicate", "chunk_index": 0},
        headers=admin_headers,
    )
    assert dup_create.status_code == 409

    dup_patch = await api_client.patch(
        "/documents/doc-1/chunks/doc-1:chunk:0",
        json={"chunk_index": 1},
        headers=admin_headers,
    )
    assert dup_patch.status_code == 409

    with chunk_backend.locks.hold("doc-1") as acquired:
        assert acquired is True
        locked_patch = await api_client.patch(
            "/documents/doc-1/chunks/doc-1:chunk:0",
            json={"pages": [9]},
            headers=admin_headers,
        )
        locked_delete = await api_client.delete(
            "/documents/doc-1/chunks/doc-1:chunk:0",
            headers=admin_headers,
        )
    assert locked_patch.status_code == 409
    assert locked_delete.status_code == 409
