"""Search, result hydration, and ranking helpers for vector retrieval."""

import asyncio
import hashlib
import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient
from qdrant_client.http.models import FieldCondition, Filter, MatchAny, MatchValue, SparseVector

from src.clients.redis import RedisCache, search_cache_revision
from src.utils.state import DocumentType

logger = logging.getLogger(__name__)
RetrievalStrategy = Literal["similarity", "rrf", "reranker"]


class SearchOperations:
    """Dense, hybrid, and reranked retrieval helpers for flat recursive chunks."""

    _RRF_RELATIVE_KEEP_RATIO = 0.5
    _RERANKER_FINAL_SCORE_THRESHOLD = 0.0
    _RERANKER_MIN_SCORE = 0.10
    _RERANKER_RELATIVE_KEEP_RATIO = 0.25
    _SEARCH_RESULT_SCHEMA_VERSION = "chunk-index-v5"
    client: QdrantClient
    cache: RedisCache
    retrieval_strategy: RetrievalStrategy
    reranker_candidate_multiplier: int
    reranker_model: str | None
    reranker_base_url: str | None
    bm25_vector_name: str
    bm25_vectors_enabled: bool | None
    collection_name: str
    _RRF_RANK_CONSTANT: int

    if TYPE_CHECKING:

        def _get_embeddings(self) -> Embeddings: ...
        def _discover_bm25_support(self) -> None: ...
        def _ensure_collection_for_vector_size(self, vector_size: int) -> None: ...
        def _get_reranker(self) -> Any: ...
        def _supports_bm25_vectors(self) -> bool: ...
        def _get_bm25_cache_signature(self) -> str: ...
        def _build_bm25_vector(
            self, text: str, *, is_query: bool = False
        ) -> SparseVector | None: ...
        def _query_points(self, **kwargs: Any) -> list[Any]: ...
        def _rrf_weight(self, rank: int) -> float: ...

    def _cache_enabled(self) -> bool:
        """Return False only when a real RedisCache has no configured Redis client."""
        return not (isinstance(self.cache, RedisCache) and not self.cache.enabled)

    async def search_similar(
        self,
        query: str,
        document_type: DocumentType | None = None,
        top_k: int = 10,
        score_threshold: float = 0.2,
    ) -> list[dict]:
        """
        Retrieve relevant indexed document context using the configured strategy.

        Args:
            query: Search query text
            document_type: Filter by document type
            top_k: Maximum number of retrieved chunk results to return
            score_threshold: Dense-stage minimum score used only by pure similarity retrieval

        Returns:
            Flat list of retrieved chunk results
        """
        await asyncio.to_thread(self._discover_bm25_support)
        bm25_known = self.bm25_vectors_enabled
        revision = (
            await asyncio.to_thread(search_cache_revision, self.cache)
            if self._cache_enabled()
            else None
        )
        cache_key = None
        if revision is not None:
            cache_key = self._build_search_cache_key(
                query=query,
                document_type=document_type,
                top_k=top_k,
                score_threshold=score_threshold,
                revision=revision,
            )
            cached_results = await asyncio.to_thread(self.cache.get_json, cache_key)
            if cached_results is not None:
                logger.debug("Returning cached retrieval results for %s", cache_key)
                return cached_results

        query_embedding = await self._get_embeddings().aembed_query(query)
        await asyncio.to_thread(self._ensure_collection_for_vector_size, len(query_embedding))
        if revision is not None and (cache_key is None or self.bm25_vectors_enabled != bm25_known):
            cache_key = self._build_search_cache_key(
                query=query,
                document_type=document_type,
                top_k=top_k,
                score_threshold=score_threshold,
                revision=revision,
            )

        limited = await self._search_one(
            query=query,
            query_embedding=query_embedding,
            query_filter=self._build_document_filter(document_type),
            top_k=top_k,
            score_threshold=score_threshold,
        )
        if cache_key is not None:
            await asyncio.to_thread(self.cache.set_json, cache_key, limited)
        return limited

    async def search_many(
        self,
        queries: list[str],
        document_type: DocumentType | None = None,
        top_k: int = 5,
        score_threshold: float = 0.2,
        *,
        rerank: bool = True,
    ) -> list[list[dict]]:
        """Retrieve query variants, checking cache before embedding misses."""
        if not queries:
            return []

        await asyncio.to_thread(self._discover_bm25_support)
        bm25_known = self.bm25_vectors_enabled
        revision = (
            await asyncio.to_thread(search_cache_revision, self.cache)
            if self._cache_enabled()
            else None
        )
        query_filter = self._build_document_filter(document_type)
        resolved: dict[int, list[dict]] = {}
        misses: list[int] = []
        if revision is not None:
            cache_keys: list[str | None] = [
                self._build_search_cache_key(
                    query=query,
                    document_type=document_type,
                    top_k=top_k,
                    score_threshold=score_threshold,
                    revision=revision,
                    rerank=rerank,
                )
                for query in queries
            ]
            lookup_keys = [key for key in cache_keys if key is not None]
            if isinstance(self.cache, RedisCache):
                cached_values = await asyncio.to_thread(self.cache.get_many_json, lookup_keys)
            else:
                cached_values = await asyncio.to_thread(
                    lambda: [self.cache.get_json(key) for key in lookup_keys]
                )
            for index, cached in enumerate(cached_values):
                if cached is None:
                    misses.append(index)
                else:
                    resolved[index] = cached
        else:
            cache_keys = [None] * len(queries)
            misses = list(range(len(queries)))

        if misses:
            missed_queries = [queries[index] for index in misses]
            embeddings = await self._get_embeddings().aembed_documents(missed_queries)
            await asyncio.to_thread(self._ensure_collection_for_vector_size, len(embeddings[0]))
            if revision is not None and self.bm25_vectors_enabled != bm25_known:
                for index in misses:
                    cache_keys[index] = self._build_search_cache_key(
                        query=queries[index],
                        document_type=document_type,
                        top_k=top_k,
                        score_threshold=score_threshold,
                        revision=revision,
                        rerank=rerank,
                    )
            fetched = await asyncio.gather(
                *[
                    self._search_one(
                        query=queries[index],
                        query_embedding=embedding,
                        query_filter=query_filter,
                        top_k=top_k,
                        score_threshold=score_threshold,
                        rerank=rerank,
                    )
                    for index, embedding in zip(misses, embeddings, strict=True)
                ]
            )
            to_cache: list[tuple[str, list[dict]]] = []
            for index, found in zip(misses, fetched, strict=True):
                if cache_key := cache_keys[index]:
                    to_cache.append((cache_key, found))
                resolved[index] = found
            if to_cache:
                if isinstance(self.cache, RedisCache):
                    await asyncio.to_thread(self.cache.set_many_json, to_cache)
                else:
                    await asyncio.to_thread(
                        lambda: [self.cache.set_json(key, found) for key, found in to_cache]
                    )

        return [resolved[index] for index in range(len(queries))]

    async def rank_candidates(
        self, query: str, results: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Apply the configured ranking and filter to one merged candidate pool."""
        return self._filter_final_results(await self._rerank_results(query, results))

    async def fetch_chunks(self, chunk_ids: list[str]) -> list[dict[str, Any]]:
        """Read current Qdrant payloads, preserving requested order and source metadata."""
        if not chunk_ids:
            return []
        query_filter = Filter(must=[FieldCondition(key="chunk_id", match=MatchAny(any=chunk_ids))])
        found: dict[str, dict[str, Any]] = {}
        offset = None
        while True:
            points, offset = await asyncio.to_thread(
                self.client.scroll,
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=100,
                with_payload=True,
                with_vectors=False,
                offset=offset,
            )
            for point in points:
                payload = point.payload or {}
                if payload.get("chunk_id") and payload.get("text"):
                    found[str(payload["chunk_id"])] = dict(payload)
            if offset is None:
                break
        return [found[chunk_id] for chunk_id in dict.fromkeys(chunk_ids) if chunk_id in found]

    async def retain_current_chunks(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep prior evidence only while the cited text and pages still exist in Qdrant."""
        chunk_ids = list({str(chunk["chunk_id"]) for chunk in chunks if chunk.get("chunk_id")})
        if not chunk_ids:
            return []

        query_filter = Filter(must=[FieldCondition(key="chunk_id", match=MatchAny(any=chunk_ids))])
        payloads: dict[tuple[str | None, str | None], list[dict[str, Any]]] = {}
        offset = None
        while True:
            points, offset = await asyncio.to_thread(
                self.client.scroll,
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=100,
                with_payload=["document_id", "chunk_id", "text", "source_locations"],
                with_vectors=False,
                offset=offset,
            )
            for point in points:
                payload = point.payload or {}
                key = (payload.get("document_id"), payload.get("chunk_id"))
                payloads.setdefault(key, []).append(payload)
            if offset is None:
                break

        current = []
        for chunk in chunks:
            key = (chunk.get("document_id"), chunk.get("chunk_id"))
            candidates = payloads.get(key, [])
            source_locations = chunk.get("source_locations") or []
            if any(
                candidate.get("text") == chunk.get("text")
                and (candidate.get("source_locations") or []) == source_locations
                for candidate in candidates
            ):
                current.append(chunk)
        return current

    async def expand_neighbors(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Append existing ±1 chunks from the same document, preserving seed ranking.

        Neighbors inherit their seed's context score, not a reranker score.
        Missing positions in legacy payloads and document boundaries are skipped.
        """
        existing_positions = {
            (result.get("document_id"), result.get("chunk_index"))
            for result in results
            if result.get("document_id") and isinstance(result.get("chunk_index"), int)
        }
        targets: dict[tuple[str, int], dict[str, Any]] = {}
        for result in results:
            if result.get("origin") == "neighbor":
                continue
            document_id = result.get("document_id")
            index = result.get("chunk_index")
            if not document_id or not isinstance(index, int):
                continue
            for neighbor_index in (index - 1, index + 1):
                if neighbor_index >= 0 and (document_id, neighbor_index) not in existing_positions:
                    targets.setdefault((document_id, neighbor_index), result)
        if not targets:
            return results

        positions: dict[str, list[int]] = {}
        for document_id, index in targets:
            positions.setdefault(document_id, []).append(index)
        query_filter = Filter(
            should=[
                Filter(
                    must=[
                        FieldCondition(key="document_id", match=MatchValue(value=document_id)),
                        FieldCondition(key="chunk_index", match=MatchAny(any=sorted(set(indices)))),
                    ]
                )
                for document_id, indices in positions.items()
            ]
        )
        seen = {result["chunk_id"] for result in results}
        neighbors: dict[tuple[str, int], dict[str, Any]] = {}
        offset = None
        while True:
            points, offset = await asyncio.to_thread(
                self.client.scroll,
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=100,
                with_payload=True,
                with_vectors=False,
                offset=offset,
            )
            for point in points:
                payload = point.payload or {}
                chunk_id = payload.get("chunk_id")
                if not chunk_id or chunk_id in seen or not payload.get("text"):
                    continue
                key = (payload["document_id"], payload["chunk_index"])
                seed = targets[key]
                neighbors[key] = {
                    **payload,
                    "origin": "neighbor",
                    "neighbor_of": seed["chunk_id"],
                    "score": seed.get("score"),
                    "final_score": seed.get("final_score", seed.get("score")),
                }
                seen.add(chunk_id)
            if offset is None:
                break
        return results + [neighbors[key] for key in targets if key in neighbors]

    async def _search_one(
        self,
        query: str,
        query_embedding: list[float],
        query_filter: Filter | None,
        top_k: int,
        score_threshold: float,
        rerank: bool = True,
    ) -> list[dict[str, Any]]:
        """Rank one query variant through first stage, hydration, and second stage."""
        results = await self._search_candidates(
            query=query,
            query_embedding=query_embedding,
            query_filter=query_filter,
            top_k=top_k,
            score_threshold=score_threshold,
            overfetch=rerank or self.retrieval_strategy != "reranker",
        )
        hydrated = self._hydrate_results(results)
        ordered = sorted(
            hydrated.values(),
            key=lambda item: item["score"],
            reverse=True,
        )
        if not rerank:
            return ordered[:top_k]
        return (await self.rank_candidates(query, ordered))[:top_k]

    def _hydrate_results(self, results: list[Any]) -> dict[str, dict[str, Any]]:
        """Build a flat map of result ID → chunk result."""
        hydrated: dict[str, dict[str, Any]] = {}
        for result in results:
            payload = dict(self._get_result_payload(result))
            result_id = str(self._get_result_id(result))
            result_score = self._get_result_score(result)
            vector_score = self._get_optional_result_score(result, "dense_score")
            bm25_score = self._get_optional_result_score(result, "bm25_score")
            rrf_score = self._get_optional_result_score(result, "rrf_score")
            hydrated[result_id] = {
                "chunk_id": payload.get("chunk_id", result_id),
                "text": payload.get("text", ""),
                "final_score": result_score,
                "retrieval_score": result_score,
                "score": result_score,
                "vector_score": vector_score if vector_score is not None else result_score,
                "bm25_score": bm25_score,
                "rrf_score": rrf_score,
                "document_id": payload.get("document_id"),
                "filename": payload.get("filename"),
                "doc_title": payload.get("doc_title"),
                "document_type": payload.get("document_type"),
                "breadcrumb": payload.get("breadcrumb"),
                "chunk_type": payload.get("chunk_type"),
                "chunk_index": payload.get("chunk_index"),
                "start_char": payload.get("start_char"),
                "end_char": payload.get("end_char"),
                "source_locations": payload.get("source_locations", []),
            }
        return hydrated

    def _build_document_filter(self, document_type: DocumentType | None) -> Filter | None:
        """Build an optional filter for a specific document type."""
        if not document_type:
            return None
        return Filter(
            must=[
                FieldCondition(
                    key="document_type",
                    match=MatchValue(value=document_type.value),
                )
            ]
        )

    def _resolve_candidate_limit(self, top_k: int) -> int:
        """Choose how many first-stage hits to fetch before fusion or reranking."""
        multiplier = 3
        if self.retrieval_strategy in {"rrf", "reranker"}:
            multiplier = self.reranker_candidate_multiplier
        return max(top_k * multiplier, top_k)

    async def _rerank_results(
        self,
        query: str,
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Apply a second-stage cross-encoder reranker when configured."""
        if self.retrieval_strategy != "reranker" or not results:
            return results

        documents = [self._build_reranker_document(result) for result in results]
        scores = await asyncio.to_thread(self._score_reranker_documents, query, documents)
        reranked: list[dict[str, Any]] = []
        for index, reranker_score in sorted(
            enumerate(scores),
            key=lambda item: item[1],
            reverse=True,
        ):
            result = dict(results[index])
            result["reranker_score"] = float(reranker_score)
            result["final_score"] = float(reranker_score)
            result["score"] = result["final_score"]
            reranked.append(result)
        return reranked

    def _filter_final_results(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Apply strategy-aware post-ranking filtering without harming first-stage recall."""
        if not results:
            return []

        if self.retrieval_strategy == "reranker":
            positive = [
                result
                for result in results
                if float(result.get("reranker_score", result.get("score", 0.0)))
                > self._RERANKER_FINAL_SCORE_THRESHOLD
            ]
            if not positive:
                return []
            top_score = float(positive[0].get("reranker_score", positive[0].get("score", 0.0)))
            cutoff = max(
                self._RERANKER_MIN_SCORE,
                top_score * self._RERANKER_RELATIVE_KEEP_RATIO,
            )
            filtered = [
                result
                for result in positive
                if float(result.get("reranker_score", result.get("score", 0.0))) >= cutoff
            ]
            return filtered or positive[:1]

        if self.retrieval_strategy == "rrf":
            top_score = float(results[0].get("rrf_score") or results[0].get("score") or 0.0)
            if top_score <= 0.0:
                return []
            return [
                result
                for result in results
                if float(result.get("rrf_score") or result.get("score") or 0.0)
                >= top_score * self._RRF_RELATIVE_KEEP_RATIO
            ]

        return results

    def _score_reranker_documents(self, query: str, documents: list[str]) -> list[float]:
        """Score documents with the configured reranker model, reusing cached scores."""
        cache_enabled = self._cache_enabled()
        cache_key = self._build_rerank_cache_key(query, documents) if cache_enabled else None
        if cache_key is not None:
            cached = self.cache.get_json(cache_key)
            if isinstance(cached, list) and len(cached) == len(documents):
                return [float(score) for score in cached]

        scores = [
            float(score)
            for score in self._get_reranker().rerank(
                query=query,
                documents=documents,
            )
        ]
        if len(scores) != len(documents):
            raise RuntimeError(
                "Reranker returned an unexpected number of scores: "
                f"expected={len(documents)}, received={len(scores)}"
            )
        if cache_key is not None:
            self.cache.set_json(cache_key, scores, ttl_seconds=7 * 24 * 3600)
        return scores

    def _build_reranker_document(self, result: dict[str, Any]) -> str:
        """Build the text payload passed to the cross-encoder reranker."""
        text = result.get("text", "")
        breadcrumb = result.get("breadcrumb")
        if breadcrumb:
            return f"[{breadcrumb}]\n{text}"
        return text

    def _build_rerank_cache_key(self, query: str, documents: list[str]) -> str:
        """Key rerank scores by model, query, and exact candidate texts."""
        digest = hashlib.sha256()
        digest.update(f"{self.reranker_model}|{self.reranker_base_url}|{query}".encode())
        for document in documents:
            digest.update(hashlib.sha256(document.encode()).digest())
        return f"rerank:{digest.hexdigest()}"

    def _build_search_cache_key(
        self,
        query: str,
        document_type: DocumentType | None,
        top_k: int,
        score_threshold: float,
        revision: str,
        rerank: bool = True,
    ) -> str:
        """Build a stable Redis key for retrieval results."""
        digest = hashlib.sha256(
            (
                f"{self.collection_name}|{query}|{document_type.value if document_type else 'all'}|"
                f"{top_k}|{score_threshold}|{self.retrieval_strategy}|"
                f"{self._SEARCH_RESULT_SCHEMA_VERSION}|{revision}|{rerank}|"
                f"{self.reranker_model or 'none'}|{self.reranker_base_url or 'local'}|"
                f"{self.reranker_candidate_multiplier}|"
                f"{self._supports_bm25_vectors()}|{self._RRF_RANK_CONSTANT}|"
                f"{self._get_bm25_cache_signature()}"
            ).encode()
        ).hexdigest()
        return f"search:{digest}"

    async def _search_candidates(
        self,
        query: str,
        query_embedding: list[float],
        query_filter: Filter | None,
        top_k: int,
        score_threshold: float,
        *,
        overfetch: bool = True,
    ) -> list[Any]:
        """Run the configured first-stage retriever.

        `score_threshold` is applied only in similarity mode. RRF gathers dense and
        BM25 candidates without an absolute score cutoff, then filters by relative
        fused score. Reranker mode also skips first-stage score filtering so the
        second-stage cross-encoder can decide the final ranking.
        """
        candidate_limit = self._resolve_candidate_limit(top_k) if overfetch else max(top_k, 1)
        if self.retrieval_strategy in {"rrf", "reranker"} and self._supports_bm25_vectors():
            bm25_query = await asyncio.to_thread(self._build_bm25_vector, query, is_query=True)
            if bm25_query is not None:
                return await self._rrf_search(
                    query_embedding=query_embedding,
                    bm25_query=bm25_query,
                    query_filter=query_filter,
                    top_k=top_k,
                    candidate_limit=candidate_limit,
                )
        candidate_threshold = None if self.retrieval_strategy == "reranker" else score_threshold
        return await self._dense_search(
            query_embedding=query_embedding,
            query_filter=query_filter,
            top_k=top_k,
            score_threshold=candidate_threshold,
            candidate_limit=candidate_limit,
        )

    async def _dense_search(
        self,
        query_embedding: list[float],
        query_filter: Filter | None,
        top_k: int,
        score_threshold: float | None,
        *,
        candidate_limit: int | None = None,
    ) -> list[Any]:
        """Run a dense-vector nearest-neighbor search."""
        return await asyncio.to_thread(
            self._query_points,
            collection_name=self.collection_name,
            query=query_embedding,
            query_filter=query_filter,
            limit=candidate_limit or self._resolve_candidate_limit(top_k),
            score_threshold=score_threshold,
            with_payload=True,
        )

    async def _rrf_search(
        self,
        query_embedding: list[float],
        bm25_query: SparseVector,
        query_filter: Filter | None,
        top_k: int,
        *,
        candidate_limit: int | None = None,
    ) -> list[Any]:
        """Fuse dense and BM25-ranked candidates with Reciprocal Rank Fusion."""
        resolved_limit = candidate_limit or self._resolve_candidate_limit(top_k)
        dense_points, bm25_points = await asyncio.gather(
            asyncio.to_thread(
                self._query_points,
                collection_name=self.collection_name,
                query=query_embedding,
                query_filter=query_filter,
                limit=resolved_limit,
                with_payload=True,
            ),
            asyncio.to_thread(
                self._query_points,
                collection_name=self.collection_name,
                query=bm25_query,
                using=self.bm25_vector_name,
                query_filter=query_filter,
                limit=resolved_limit,
                with_payload=True,
            ),
        )
        return self._fuse_with_rrf(
            dense_points=dense_points,
            bm25_points=bm25_points,
            limit=resolved_limit,
        )

    def _fuse_with_rrf(
        self,
        dense_points: list[Any],
        bm25_points: list[Any],
        limit: int,
    ) -> list[Any]:
        """Merge dense and BM25 rankings using the standard RRF formula."""
        fused_scores: dict[str, float] = {}
        dense_scores: dict[str, float] = {}
        bm25_scores: dict[str, float] = {}
        point_by_id: dict[str, Any] = {}

        for rank, point in enumerate(dense_points, start=1):
            point_id = str(self._get_result_id(point))
            fused_scores[point_id] = fused_scores.get(point_id, 0.0) + self._rrf_weight(rank)
            dense_scores[point_id] = self._get_result_score(point)
            point_by_id.setdefault(point_id, point)

        for rank, point in enumerate(bm25_points, start=1):
            point_id = str(self._get_result_id(point))
            fused_scores[point_id] = fused_scores.get(point_id, 0.0) + self._rrf_weight(rank)
            bm25_scores[point_id] = self._get_result_score(point)
            point_by_id.setdefault(point_id, point)

        fused: list[Any] = []
        for point_id, score in sorted(fused_scores.items(), key=lambda item: item[1], reverse=True):
            source = point_by_id[point_id]
            fused.append(
                SimpleNamespace(
                    id=self._get_result_id(source),
                    score=float(score),
                    payload=dict(self._get_result_payload(source)),
                    dense_score=dense_scores.get(point_id),
                    bm25_score=bm25_scores.get(point_id),
                    rrf_score=float(score),
                )
            )
        return fused[:limit]

    def _get_result_id(self, result: Any) -> Any:
        """Read a point identifier from either a ScoredPoint or a test double."""
        return result.id

    def _get_result_score(self, result: Any) -> float:
        """Read the main ranking score from either a ScoredPoint or a test double."""
        return float(result.score)

    def _get_optional_result_score(self, result: Any, field: str) -> float | None:
        """Read an auxiliary ranking score when it is available."""
        value = getattr(result, field, None)
        if value is None:
            return None
        return float(value)

    def _get_result_payload(self, result: Any) -> dict[str, Any]:
        """Read a result payload from either a ScoredPoint or a test double."""
        return result.payload or {}
