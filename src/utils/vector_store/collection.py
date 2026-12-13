"""Qdrant collection lifecycle and client-compatibility helpers."""

import logging
from typing import Any, Literal

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    ExtendedPointId,
    FieldCondition,
    Filter,
    MatchValue,
    Modifier,
    PointStruct,
    SparseVectorParams,
    UpdateStatus,
    VectorParams,
)

logger = logging.getLogger(__name__)
RetrievalStrategy = Literal["similarity", "rrf", "reranker"]


class CollectionOperations:
    """Collection lifecycle helpers shared by vector-store operations."""

    client: QdrantClient
    collection_name: str
    vector_size: int
    bm25_vector_name: str
    bm25_vectors_enabled: bool | None
    retrieval_strategy: RetrievalStrategy
    _rrf_warning_emitted: bool
    _verified_collection: tuple[str, int] | None

    def ensure_collection(self) -> None:
        """Create the collection if it does not exist and detect BM25-vector support."""
        self._ensure_collection_for_vector_size(self.vector_size)

    def _discover_bm25_support(self) -> None:
        """Populate BM25 support from existing collection metadata without creating it."""
        if self.bm25_vectors_enabled is not None:
            return
        if not self.client.collection_exists(self.collection_name):
            return
        info = self.client.get_collection(self.collection_name)
        current_vector_size = self._get_collection_vector_size(info)
        self.bm25_vectors_enabled = self._collection_has_bm25_vectors(info)
        if current_vector_size is not None:
            self.vector_size = current_vector_size
            if self.bm25_vectors_enabled:
                self._verified_collection = (self.collection_name, current_vector_size)

    def _ensure_collection_for_vector_size(self, vector_size: int) -> None:
        """Ensure the collection exists and matches the requested dense vector size."""
        verified = getattr(self, "_verified_collection", None)
        if (
            verified == (self.collection_name, vector_size)
            and self.bm25_vectors_enabled is not None
        ):
            return

        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE,
                ),
                sparse_vectors_config=self._build_bm25_vectors_config(),
            )
            self.bm25_vectors_enabled = True
            self.vector_size = vector_size
            self._verified_collection = (self.collection_name, vector_size)
            logger.info(
                "Created Qdrant collection: %s",
                self.collection_name,
                extra={"vector_size": vector_size},
            )
            return

        info = self.client.get_collection(self.collection_name)
        current_vector_size = self._get_collection_vector_size(info)
        if current_vector_size is not None and current_vector_size != vector_size:
            points_count = getattr(info, "points_count", 0) or 0
            if points_count == 0:
                logger.warning(
                    "Recreating empty Qdrant collection %s due to vector size mismatch",
                    self.collection_name,
                    extra={
                        "configured_vector_size": current_vector_size,
                        "embedding_vector_size": vector_size,
                    },
                )
                self.client.delete_collection(self.collection_name)
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=vector_size,
                        distance=Distance.COSINE,
                    ),
                    sparse_vectors_config=self._build_bm25_vectors_config(),
                )
                self.bm25_vectors_enabled = True
                self.vector_size = vector_size
                self._verified_collection = (self.collection_name, vector_size)
                return
            raise RuntimeError(
                "Qdrant collection vector size mismatch: "
                f"collection={current_vector_size}, embeddings={vector_size}. "
                f"Recreate collection '{self.collection_name}' or use a matching embedding model."
            )

        self.bm25_vectors_enabled = self._collection_has_bm25_vectors(info)
        self.vector_size = current_vector_size or vector_size
        if self.bm25_vectors_enabled:
            self._verified_collection = (self.collection_name, vector_size)
            return

        try:
            self.client.update_collection(
                collection_name=self.collection_name,
                sparse_vectors_config=self._build_bm25_vectors_config(),
            )
        except Exception as exc:
            self.bm25_vectors_enabled = False
            self._verified_collection = (self.collection_name, vector_size)
            if self.retrieval_strategy == "rrf" and not self._rrf_warning_emitted:
                logger.warning(
                    "Collection %s does not support BM25 vectors yet; "
                    "RRF will fall back to dense-only retrieval until the collection is recreated "
                    "or reindexed. Update error: %s",
                    self.collection_name,
                    exc,
                )
                self._rrf_warning_emitted = True
            return

        self.bm25_vectors_enabled = self._collection_has_bm25_vectors()
        self._verified_collection = (self.collection_name, vector_size)

    def _query_points(self, **kwargs: Any) -> list[Any]:
        """Normalize Qdrant query responses across client versions and test doubles."""
        if hasattr(self.client, "query_points"):
            response = self.client.query_points(**kwargs)
            if isinstance(response, list):
                return response
            points = getattr(response, "points", None)
            if points is not None:
                return list(points)
            result = getattr(response, "result", None)
            if result is not None:
                return list(result)
            raise TypeError(f"Unsupported query_points response type: {type(response)!r}")

        if kwargs.get("using") or kwargs.get("prefetch"):
            raise RuntimeError(
                "Hybrid retrieval requires a qdrant-client with query_points support."
            )

        legacy_search = getattr(self.client, "search", None)
        if legacy_search is None:
            raise RuntimeError("This qdrant-client build does not expose a compatible search API.")

        return list(
            legacy_search(
                collection_name=kwargs["collection_name"],
                query_vector=kwargs["query"],
                query_filter=kwargs.get("query_filter"),
                limit=kwargs["limit"],
                score_threshold=kwargs.get("score_threshold"),
            )
        )

    def _build_bm25_vectors_config(self) -> dict[str, SparseVectorParams]:
        """Return the BM25 vector configuration used for hybrid retrieval."""
        return {
            self.bm25_vector_name: SparseVectorParams(
                modifier=Modifier.IDF,
            )
        }

    def _collection_has_bm25_vectors(self, info: Any | None = None) -> bool:
        """Check whether the current collection exposes the configured BM25 vector field."""
        if info is None:
            info = self.client.get_collection(self.collection_name)
        sparse_vectors = getattr(info.config.params, "sparse_vectors", None)
        if sparse_vectors is None:
            return False
        return self.bm25_vector_name in sparse_vectors

    def _get_collection_vector_size(self, info: Any) -> int | None:
        """Read the dense vector size from a Qdrant collection info object."""
        vectors = getattr(info.config.params, "vectors", None)
        if vectors is None:
            return None
        size = getattr(vectors, "size", None)
        if size is not None:
            return int(size)
        if isinstance(vectors, dict):
            first = next(iter(vectors.values()), None)
            if first is not None and getattr(first, "size", None) is not None:
                return int(first.size)
        return None

    def _supports_bm25_vectors(self) -> bool:
        """Return whether BM25 vectors are available in the current collection."""
        return self.bm25_vectors_enabled is True

    def list_documents(self) -> list[dict[str, Any]]:
        """Return a summary of all documents currently in the Qdrant collection."""
        docs: dict[str, dict[str, Any]] = {}
        offset = None
        while True:
            result, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=100,
                with_payload=["document_id", "filename", "doc_title"],
                offset=offset,
            )
            for point in result:
                payload = point.payload or {}
                doc_id = payload.get("document_id")
                if not doc_id:
                    continue
                if doc_id in docs:
                    docs[doc_id]["chunks"] += 1
                else:
                    docs[doc_id] = {
                        "document_id": doc_id,
                        "filename": payload.get("filename", ""),
                        "doc_title": payload.get("doc_title"),
                        "chunks": 1,
                    }
            if offset is None:
                break
        return sorted(docs.values(), key=lambda d: d["filename"])

    def find_document_ids_by_filename(self, filename: str) -> set[str]:
        """Return the set of document IDs whose chunks carry the given filename."""
        if not self.client.collection_exists(self.collection_name):
            return set()
        ids: set[str] = set()
        offset = None
        while True:
            result, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=Filter(
                    must=[FieldCondition(key="filename", match=MatchValue(value=filename))]
                ),
                limit=100,
                with_payload=["document_id"],
                offset=offset,
            )
            for point in result:
                doc_id = (point.payload or {}).get("document_id")
                if doc_id:
                    ids.add(doc_id)
            if offset is None:
                break
        return ids

    def list_document_point_ids(self, document_id: str) -> list[ExtendedPointId]:
        """List the Qdrant point IDs currently associated with a document."""
        document_filter = Filter(
            must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
        )
        ids: list[ExtendedPointId] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=document_filter,
                limit=100,
                with_payload=False,
                offset=offset,
            )
            ids.extend(point.id for point in points)
            if offset is None:
                return ids

    def list_document_points(self, document_id: str) -> list[Any]:
        """Return all Qdrant points (payload only) belonging to a document."""
        if not self.client.collection_exists(self.collection_name):
            return []
        document_filter = Filter(
            must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
        )
        points: list[Any] = []
        offset = None
        while True:
            batch, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=document_filter,
                limit=100,
                with_payload=True,
                with_vectors=False,
                offset=offset,
            )
            points.extend(batch)
            if offset is None:
                return points

    def get_document_chunk_points(self, document_id: str, chunk_id: str) -> list[Any]:
        """Return Qdrant points matching both document_id and chunk_id."""
        if not self.client.collection_exists(self.collection_name):
            return []
        chunk_filter = Filter(
            must=[
                FieldCondition(key="document_id", match=MatchValue(value=document_id)),
                FieldCondition(key="chunk_id", match=MatchValue(value=chunk_id)),
            ]
        )
        points: list[Any] = []
        offset = None
        while True:
            batch, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=chunk_filter,
                limit=100,
                with_payload=True,
                with_vectors=False,
                offset=offset,
            )
            points.extend(batch)
            if offset is None:
                return points

    def upsert_point(self, point: PointStruct) -> None:
        """Upsert one Qdrant point and wait for completion."""
        result = self.client.upsert(
            collection_name=self.collection_name,
            points=[point],
            wait=True,
        )
        if result.status != UpdateStatus.COMPLETED:
            raise TimeoutError(f"Qdrant did not complete the upsert ({result.status}).")

    def overwrite_point_payload(
        self,
        point_id: ExtendedPointId,
        payload: dict[str, Any],
    ) -> None:
        """Atomically replace a point's payload without modifying its vectors."""
        result = self.client.overwrite_payload(
            collection_name=self.collection_name,
            payload=payload,
            points=[point_id],
            wait=True,
        )
        if result.status != UpdateStatus.COMPLETED:
            raise TimeoutError(f"Qdrant did not complete the payload update ({result.status}).")

    def delete_points(self, point_ids: list[ExtendedPointId]) -> None:
        """Delete Qdrant points by ID and wait for completion."""
        if not point_ids or not self.client.collection_exists(self.collection_name):
            return
        result = self.client.delete(
            collection_name=self.collection_name,
            points_selector=point_ids,
            wait=True,
        )
        if result.status != UpdateStatus.COMPLETED:
            raise TimeoutError(f"Qdrant did not complete the deletion ({result.status}).")

    def delete_document_chunks(self, document_id: str) -> None:
        """Delete all Qdrant points associated with the given document ID."""
        if not self.client.collection_exists(self.collection_name):
            return
        result = self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
            ),
            wait=True,
        )
        if result.status != UpdateStatus.COMPLETED:
            raise TimeoutError(f"Qdrant did not complete the deletion ({result.status}).")
