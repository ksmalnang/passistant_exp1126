"""Document-scoped CRUD operations for indexed chunks in Qdrant and Neo4j."""

from __future__ import annotations

import asyncio
import logging
import sys
import uuid
from dataclasses import dataclass, field
from typing import Any

import tiktoken
from qdrant_client.http.models import PointStruct

from src.clients.redis import RedisCache, get_cache, invalidate_search_cache
from src.config import get_settings
from src.services.document_locks import (
    DocumentLockedError,
    DocumentLockRegistry,
    document_locks,
    knowledge_base_lock,
)

logger = logging.getLogger(__name__)


class _UnsetType:
    """Sentinel distinguishing an omitted PATCH field from explicit None."""


UNSET = _UnsetType()


class DocumentNotFoundError(LookupError):
    """Raised when no indexed chunks exist for the requested document."""

    def __init__(self, document_id: str) -> None:
        self.document_id = document_id
        super().__init__(f"No indexed document found with id '{document_id}'.")


class ChunkNotFoundError(LookupError):
    """Raised when the requested chunk does not exist in the document."""

    def __init__(self, document_id: str, chunk_id: str) -> None:
        self.document_id = document_id
        self.chunk_id = chunk_id
        super().__init__(f"Chunk '{chunk_id}' not found in document '{document_id}'.")


class ChunkConflictError(ValueError):
    """Raised when a chunk mutation conflicts with an existing chunk in the document."""


@dataclass(slots=True)
class ChunkRecord:
    """Normalized representation of an indexed document chunk."""

    chunk_id: str
    document_id: str
    filename: str
    text: str
    doc_title: str | None = None
    document_type: str | None = None
    chunk_index: int | None = None
    pages: list[int] = field(default_factory=list)
    source_locations: list[dict[str, Any]] = field(default_factory=list)
    breadcrumb: str | None = None
    token_count: int | None = None
    start_char: int | None = None
    end_char: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "filename": self.filename,
            "doc_title": self.doc_title,
            "document_type": self.document_type,
            "text": self.text,
            "chunk_index": self.chunk_index,
            "pages": list(self.pages),
            "source_locations": list(self.source_locations),
            "breadcrumb": self.breadcrumb,
            "token_count": self.token_count,
            "start_char": self.start_char,
            "end_char": self.end_char,
        }


@dataclass(slots=True)
class ChunkListPage:
    """Paginated list of chunks belonging to one document."""

    document_id: str
    filename: str
    total: int
    limit: int
    offset: int
    doc_title: str | None = None
    document_type: str | None = None
    chunks: list[ChunkRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "doc_title": self.doc_title,
            "document_type": self.document_type,
            "total": self.total,
            "limit": self.limit,
            "offset": self.offset,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }


@dataclass(slots=True)
class ChunkDeleteResult:
    """Outcome of deleting one chunk from a document."""

    document_id: str
    chunk_id: str
    remaining_chunks: int


def _extract_pages(payload: dict[str, Any]) -> list[int]:
    pages: set[int] = set()
    for location in payload.get("source_locations") or []:
        if isinstance(location, dict):
            page = location.get("page")
            if isinstance(page, int) and not isinstance(page, bool) and page >= 1:
                pages.add(page)
    return sorted(pages)


def _normalize_breadcrumb(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _normalize_pages(pages: list[int] | None) -> list[int]:
    if pages is None:
        return [1]
    return sorted(set(pages))


def _record_from_payload(payload: dict[str, Any]) -> ChunkRecord:
    raw_index = payload.get("chunk_index")
    chunk_index = (
        raw_index if isinstance(raw_index, int) and not isinstance(raw_index, bool) else None
    )
    raw_tokens = payload.get("token_count")
    token_count = (
        raw_tokens if isinstance(raw_tokens, int) and not isinstance(raw_tokens, bool) else None
    )
    raw_start = payload.get("start_char")
    start_char = (
        raw_start if isinstance(raw_start, int) and not isinstance(raw_start, bool) else None
    )
    raw_end = payload.get("end_char")
    end_char = raw_end if isinstance(raw_end, int) and not isinstance(raw_end, bool) else None
    source_locations = [
        dict(loc) for loc in (payload.get("source_locations") or []) if isinstance(loc, dict)
    ]
    return ChunkRecord(
        chunk_id=str(payload.get("chunk_id") or ""),
        document_id=str(payload.get("document_id") or ""),
        filename=str(payload.get("filename") or ""),
        doc_title=payload.get("doc_title"),
        document_type=payload.get("document_type"),
        text=str(payload.get("text") or ""),
        chunk_index=chunk_index,
        pages=_extract_pages(payload),
        source_locations=source_locations,
        breadcrumb=_normalize_breadcrumb(payload.get("breadcrumb")),
        token_count=token_count,
        start_char=start_char,
        end_char=end_char,
    )


def _chunk_sort_key(record: ChunkRecord) -> tuple[int, str]:
    index = record.chunk_index if record.chunk_index is not None else sys.maxsize
    return (index, record.chunk_id)


def _embed_input(text: str, breadcrumb: str | None) -> str:
    return f"{breadcrumb}\n{text}" if breadcrumb else text


class ChunkManagementService:
    """Create, read, update, and delete indexed chunks scoped by document."""

    def __init__(
        self,
        vector_store: Any | None = None,
        cache: RedisCache | None = None,
        locks: DocumentLockRegistry | None = None,
        graph_indexer: Any | None = None,
    ) -> None:
        if vector_store is None:
            from src.utils.vector_store import VectorStoreTools

            vector_store = VectorStoreTools()
        if graph_indexer is None:
            from src.graph.indexing import build_graph_chunk_indexer

            graph_indexer = build_graph_chunk_indexer()
        self._vs = vector_store
        self._cache = cache if cache is not None else get_cache()
        self._locks = locks if locks is not None else document_locks
        self._graph_indexer = graph_indexer

        settings = get_settings()
        self._chunk_encoding = settings.CHUNK_ENCODING
        self._chunk_size = settings.CHUNK_SIZE_TOKENS
        self._chunk_overlap = settings.CHUNK_OVERLAP_TOKENS

    def list_chunks(
        self,
        document_id: str,
        *,
        limit: int = 50,
        offset: int = 0,
        page: int | None = None,
    ) -> ChunkListPage:
        """Return ordered chunks for a document, optionally filtered by page."""
        points = self._vs.list_document_points(document_id)
        if not points:
            raise DocumentNotFoundError(document_id)

        records = sorted(
            (_record_from_payload(point.payload or {}) for point in points),
            key=_chunk_sort_key,
        )
        first = records[0]
        if page is not None:
            records = [record for record in records if page in record.pages]

        return ChunkListPage(
            document_id=document_id,
            filename=first.filename,
            doc_title=first.doc_title,
            document_type=first.document_type,
            total=len(records),
            limit=limit,
            offset=offset,
            chunks=records[offset : offset + limit],
        )

    def get_chunk(self, document_id: str, chunk_id: str) -> ChunkRecord:
        """Return one indexed chunk belonging to the given document."""
        points = self._vs.get_document_chunk_points(document_id, chunk_id)
        if not points:
            raise ChunkNotFoundError(document_id, chunk_id)
        return _record_from_payload(points[0].payload or {})

    async def create_chunk(
        self,
        document_id: str,
        *,
        text: str,
        pages: list[int] | None = None,
        breadcrumb: str | None = None,
        chunk_index: int | None = None,
    ) -> ChunkRecord:
        """Create and embed a new chunk under an existing indexed document."""
        cleaned_text = text.strip()
        cleaned_breadcrumb = _normalize_breadcrumb(breadcrumb)
        normalized_pages = _normalize_pages(pages)

        with self._locks.hold(document_id) as acquired:
            if not acquired:
                raise DocumentLockedError(document_id)

            existing_points = await asyncio.to_thread(self._vs.list_document_points, document_id)
            if not existing_points:
                raise DocumentNotFoundError(document_id)

            existing_payloads = [point.payload or {} for point in existing_points]
            existing_chunk_ids = {
                str(p["chunk_id"]) for p in existing_payloads if p.get("chunk_id")
            }
            existing_indices = {
                p["chunk_index"]
                for p in existing_payloads
                if isinstance(p.get("chunk_index"), int)
                and not isinstance(p.get("chunk_index"), bool)
            }

            if chunk_index is None:
                resolved_index = max(existing_indices, default=-1) + 1
            else:
                if chunk_index in existing_indices:
                    raise ChunkConflictError(
                        f"Chunk index {chunk_index} already exists in document '{document_id}'."
                    )
                resolved_index = chunk_index

            candidate_id = f"{document_id}:chunk:{resolved_index}"
            chunk_id = (
                candidate_id
                if candidate_id not in existing_chunk_ids
                else f"{document_id}:chunk:{uuid.uuid4().hex[:12]}"
            )

            sample = existing_payloads[0]
            payload: dict[str, Any] = {
                "chunk_id": chunk_id,
                "text": cleaned_text,
                "document_id": document_id,
                "filename": str(sample.get("filename") or ""),
                "doc_title": sample.get("doc_title"),
                "document_type": str(sample.get("document_type") or "other"),
                "chunk_type": "chunk",
                "chunk_index": resolved_index,
                "start_char": None,
                "end_char": None,
                "token_count": self._count_tokens(cleaned_text),
                "chunk_encoding": self._chunk_encoding,
                "chunk_size_tokens": self._chunk_size,
                "chunk_overlap_tokens": self._chunk_overlap,
                "source_locations": [{"page": page} for page in normalized_pages],
            }
            if cleaned_breadcrumb:
                payload["breadcrumb"] = cleaned_breadcrumb

            embed_text = _embed_input(cleaned_text, cleaned_breadcrumb)
            embeddings = await self._vs._get_embeddings().aembed_documents([embed_text])
            embedding = embeddings[0]

            await asyncio.to_thread(
                self._commit_upsert,
                document_id,
                str(uuid.uuid4()),
                embedding,
                embed_text,
                payload,
                [],
            )

        self._cache.delete_prefix(f"doc:{document_id}:")
        return _record_from_payload(payload)

    async def update_chunk(
        self,
        document_id: str,
        chunk_id: str,
        *,
        text: str | _UnsetType = UNSET,
        pages: list[int] | _UnsetType = UNSET,
        breadcrumb: str | None | _UnsetType = UNSET,
        chunk_index: int | _UnsetType = UNSET,
    ) -> ChunkRecord:
        """Partially update an existing chunk, re-embedding only when content changes."""
        with self._locks.hold(document_id) as acquired:
            if not acquired:
                raise DocumentLockedError(document_id)

            existing_points = await asyncio.to_thread(self._vs.list_document_points, document_id)
            if not existing_points:
                raise DocumentNotFoundError(document_id)

            matched = [
                point
                for point in existing_points
                if str((point.payload or {}).get("chunk_id") or "") == chunk_id
            ]
            if not matched:
                raise ChunkNotFoundError(document_id, chunk_id)

            primary = matched[0]
            duplicate_ids = [point.id for point in matched[1:]]
            old_payload = dict(primary.payload or {})
            new_payload = dict(old_payload)

            if not isinstance(chunk_index, _UnsetType):
                other_indices = {
                    (point.payload or {}).get("chunk_index")
                    for point in existing_points
                    if str((point.payload or {}).get("chunk_id") or "") != chunk_id
                    and isinstance((point.payload or {}).get("chunk_index"), int)
                    and not isinstance((point.payload or {}).get("chunk_index"), bool)
                }
                if chunk_index in other_indices:
                    raise ChunkConflictError(
                        f"Chunk index {chunk_index} already exists in document '{document_id}'."
                    )
                new_payload["chunk_index"] = chunk_index

            old_text = str(old_payload.get("text") or "")
            new_text = old_text if isinstance(text, _UnsetType) else text.strip()
            if new_text != old_text:
                new_payload["text"] = new_text
                new_payload["token_count"] = self._count_tokens(new_text)
                new_payload["start_char"] = None
                new_payload["end_char"] = None

            old_breadcrumb = _normalize_breadcrumb(old_payload.get("breadcrumb"))
            if isinstance(breadcrumb, _UnsetType):
                new_breadcrumb = old_breadcrumb
            else:
                new_breadcrumb = _normalize_breadcrumb(breadcrumb)
                if new_breadcrumb:
                    new_payload["breadcrumb"] = new_breadcrumb
                else:
                    new_payload.pop("breadcrumb", None)

            if not isinstance(pages, _UnsetType):
                new_payload["source_locations"] = [
                    {"page": page} for page in _normalize_pages(pages)
                ]

            needs_reembed = (new_text != old_text) or (new_breadcrumb != old_breadcrumb)
            if needs_reembed:
                embed_text = _embed_input(new_text, new_breadcrumb)
                embeddings = await self._vs._get_embeddings().aembed_documents([embed_text])
                await asyncio.to_thread(
                    self._commit_upsert,
                    document_id,
                    primary.id,
                    embeddings[0],
                    embed_text,
                    new_payload,
                    duplicate_ids,
                )
            else:
                await asyncio.to_thread(
                    self._commit_payload_update,
                    document_id,
                    primary.id,
                    new_payload,
                    duplicate_ids,
                )

        self._cache.delete_prefix(f"doc:{document_id}:")
        return _record_from_payload(new_payload)

    def delete_chunk(self, document_id: str, chunk_id: str) -> ChunkDeleteResult:
        """Delete one chunk from Qdrant, invalidate search cache, and sync Neo4j."""
        with self._locks.hold(document_id) as acquired:
            if not acquired:
                raise DocumentLockedError(document_id)

            existing_points = self._vs.list_document_points(document_id)
            if not existing_points:
                raise DocumentNotFoundError(document_id)

            matched = [
                point
                for point in existing_points
                if str((point.payload or {}).get("chunk_id") or "") == chunk_id
            ]
            if not matched:
                raise ChunkNotFoundError(document_id, chunk_id)

            remaining = len(existing_points) - len(matched)
            with knowledge_base_lock:
                try:
                    self._vs.delete_points([point.id for point in matched])
                finally:
                    invalidate_search_cache(self._cache)
                self._sync_delete_graph(document_id, chunk_id, remaining=remaining)

        self._cache.delete_prefix(f"doc:{document_id}:")
        return ChunkDeleteResult(
            document_id=document_id,
            chunk_id=chunk_id,
            remaining_chunks=remaining,
        )

    def _count_tokens(self, text: str) -> int:
        encoder = tiktoken.get_encoding(self._chunk_encoding)
        return len(encoder.encode_ordinary(text))

    def _build_vectors(
        self,
        embedding: list[float],
        embed_text: str,
    ) -> dict[str, Any] | list[float]:
        self._vs._ensure_collection_for_vector_size(len(embedding))
        bm25_vector = None
        if self._vs._supports_bm25_vectors():
            bm25_vector = self._vs._build_bm25_vector(embed_text)
        if bm25_vector is not None:
            return {
                "": embedding,
                self._vs.bm25_vector_name: bm25_vector,
            }
        return embedding

    def _commit_upsert(
        self,
        document_id: str,
        point_id: Any,
        embedding: list[float],
        embed_text: str,
        payload: dict[str, Any],
        duplicate_ids: list[Any],
    ) -> None:
        with knowledge_base_lock:
            try:
                vectors = self._build_vectors(embedding, embed_text)
                self._vs.upsert_point(PointStruct(id=point_id, vector=vectors, payload=payload))
                if duplicate_ids:
                    self._vs.delete_points(duplicate_ids)
            finally:
                invalidate_search_cache(self._cache)
            self._sync_upsert_graph(document_id, payload)

    def _commit_payload_update(
        self,
        document_id: str,
        point_id: Any,
        payload: dict[str, Any],
        duplicate_ids: list[Any],
    ) -> None:
        with knowledge_base_lock:
            try:
                self._vs.overwrite_point_payload(point_id, payload)
                if duplicate_ids:
                    self._vs.delete_points(duplicate_ids)
            finally:
                invalidate_search_cache(self._cache)
            self._sync_upsert_graph(document_id, payload)

    def _sync_upsert_graph(self, document_id: str, payload: dict[str, Any]) -> None:
        if self._graph_indexer is None:
            return
        from src.graph.indexing import chunk_from_payload

        try:
            self._graph_indexer.index_chunks([chunk_from_payload(payload)])
        except Exception as exc:
            logger.warning(
                "Graph chunk sync deferred for document %s chunk %s: %s",
                document_id,
                payload.get("chunk_id"),
                exc,
            )

    def _sync_delete_graph(self, document_id: str, chunk_id: str, *, remaining: int) -> None:
        if self._graph_indexer is None:
            return
        try:
            if remaining > 0:
                self._graph_indexer.delete_chunk(chunk_id)
            else:
                self._graph_indexer.delete_document(document_id)
        except Exception as exc:
            logger.warning(
                "Graph chunk deletion deferred for document %s chunk %s: %s",
                document_id,
                chunk_id,
                exc,
            )


_default_chunk_service: ChunkManagementService | None = None


def get_chunk_management_service() -> ChunkManagementService:
    """Return the process-wide chunk management service."""
    global _default_chunk_service
    if _default_chunk_service is None:
        _default_chunk_service = ChunkManagementService()
    return _default_chunk_service
