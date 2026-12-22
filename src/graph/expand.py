"""Bounded graph expansion and evidence consolidation for Qdrant seed results."""

from __future__ import annotations

import logging
import math
import time
from typing import Any

from src.graph.store import GraphStore

logger = logging.getLogger(__name__)

SPECIFIC_QUERY_ENTITY_TYPES = frozenset(
    {
        "Course",
        "ElectiveGroup",
        "GraduateLearningOutcome",
        "AcademicPathway",
        "Regulation",
        "Requirement",
        "Deadline",
        "Evaluation",
        "Scholarship",
        "Organization",
        "Role",
    }
)

MULTI_HOP_MARKERS = (
    " dan ",
    " serta ",
    " atau ",
    "beda",
    "perbedaan",
    "banding",
    "selain",
    " jika ",
    " kalau ",
    "syarat",
    "prosedur",
    "bagaimana",
    "gimana",
    "apa saja",
)


class GraphExpander:
    """Propose graph candidate IDs while preserving all direct retrieval candidates."""

    def __init__(self, store: GraphStore, settings: Any):
        self._store = store
        self._settings = settings

    def available(self) -> bool:
        try:
            self._store.verify()
            return True
        except Exception as exc:
            logger.warning("Neo4j is unavailable; using vector-only retrieval: %s", exc)
            return False

    def should_expand(self, query: str) -> bool:
        if self._settings.GRAPH_RAG_ROUTING == "always":
            return True
        lowered = f" {query.lower()} "
        return any(marker in lowered for marker in MULTI_HOP_MARKERS)

    def expand(
        self,
        query: str,
        results: list[dict[str, Any]],
        top_k: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        trace: dict[str, Any] = {
            "used": False,
            "seed_entities": 0,
            "expanded_entities": 0,
            "extra_chunks": 0,
            "elapsed_ms": 0.0,
        }
        if not results or top_k <= 0:
            return results, trace
        if not self.should_expand(query):
            trace["skipped"] = "routing"
            return results, trace

        started = time.perf_counter()
        existing_ids = [str(result["chunk_id"]) for result in results if result.get("chunk_id")]
        seed_ids = existing_ids[: self._settings.GRAPH_RAG_SEED_CHUNKS]
        if not seed_ids:
            return results, trace
        try:
            seeds = self._store.seed_entities(
                seed_chunk_ids=seed_ids,
                query=query,
                max_entities=self._settings.GRAPH_RAG_MAX_ENTITIES,
                max_frequency=self._settings.GRAPH_RAG_MAX_ENTITY_FREQUENCY,
            )
            query_seeds = [
                seed
                for seed in seeds
                if seed.get("source") == "query"
                and seed.get("entity_type") in SPECIFIC_QUERY_ENTITY_TYPES
            ]
            if query_seeds:
                broad_query_seeds = [
                    seed
                    for seed in seeds
                    if seed.get("source") == "query"
                    and seed.get("entity_type") not in SPECIFIC_QUERY_ENTITY_TYPES
                ]
                chunk_seeds = [seed for seed in seeds if seed.get("source") == "chunk"][:3]
                traversal_seeds = query_seeds
                seeds = query_seeds + broad_query_seeds + chunk_seeds
            else:
                traversal_seeds = seeds
            expanded = self._store.expand_entities(
                entity_ids=[seed["entity_id"] for seed in traversal_seeds],
                allowed_relationships=self._settings.GRAPH_RAG_ALLOWED_RELATIONSHIPS,
                max_hops=self._settings.GRAPH_RAG_MAX_HOPS,
                max_entities=self._settings.GRAPH_RAG_MAX_ENTITIES,
                max_frequency=self._settings.GRAPH_RAG_MAX_ENTITY_FREQUENCY,
            )
            weights = self._entity_weights(seeds, expanded, has_specific_query=bool(query_seeds))
            candidate_ids = sorted(weights)
            extra_limit = self._settings.GRAPH_RAG_MAX_EXTRA_CHUNKS
            extra_chunks = self._store.chunks_for_entities(
                entity_ids=candidate_ids,
                exclude_chunk_ids=existing_ids,
                limit=extra_limit,
                entity_weights=weights,
            )
        except Exception as exc:
            logger.warning("Graph expansion failed; using vector-only results: %s", exc)
            trace["error"] = str(exc)
            return results, trace

        trace.update(
            {
                "used": True,
                "seed_entities": len(seeds),
                "expanded_entities": len(expanded),
                "extra_chunks": len(extra_chunks),
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        )
        if not extra_chunks:
            return results, trace

        graph_results: list[dict[str, Any]] = []
        for chunk in extra_chunks:
            item: dict[str, Any] = {
                "chunk_id": chunk["chunk_id"],
                "origin": "graph",
                "graph_entities": chunk.get("entities") or [],
                "graph_shared": chunk.get("shared") or 0,
            }
            if chunk.get("graph_score") is not None:
                item["graph_score"] = round(float(chunk["graph_score"]), 4)
            graph_results.append(item)
        merged = results + graph_results
        trace["graph_chunk_ids"] = [chunk["chunk_id"] for chunk in graph_results]
        trace["returned"] = len(merged)
        return merged, trace

    @staticmethod
    def _entity_weights(
        seeds: list[dict[str, Any]],
        expanded: list[dict[str, Any]],
        *,
        has_specific_query: bool,
    ) -> dict[str, float]:
        """Weight candidate entities by IDF specificity, query provenance, and hop distance."""
        weights: dict[str, float] = {}

        def _idf(entity: dict[str, Any]) -> float:
            df = max(int(entity.get("df") or 1), 1)
            return 1.0 / math.log(2.0 + df)

        for entity in seeds:
            eid = str(entity["entity_id"])
            if entity.get("source") == "query":
                mult = 3.0 if entity.get("entity_type") in SPECIFIC_QUERY_ENTITY_TYPES else 1.5
            else:
                mult = 0.5 if has_specific_query else 1.0
            weight = round(mult * _idf(entity), 4)
            weights[eid] = max(weights.get(eid, 0.0), weight)

        for entity in expanded:
            eid = str(entity["entity_id"])
            hop = int(entity.get("hop") or 1)
            hop_mult = 1.25 if hop <= 1 else 0.6
            confidence = float(entity.get("confidence") or 1.0)
            confidence = min(max(confidence, 0.1), 1.0)
            weight = round(hop_mult * confidence * _idf(entity), 4)
            weights[eid] = max(weights.get(eid, 0.0), weight)

        return weights


def build_graph_expander(settings: Any) -> GraphExpander | None:
    """Build the expander only when graph retrieval is enabled and configured."""
    if not settings.GRAPH_RAG_ENABLED:
        return None
    if settings.RETRIEVAL_STRATEGY != "reranker":
        logger.warning("Graph candidate selection requires RETRIEVAL_STRATEGY=reranker")
        return None
    if not settings.NEO4J_PASSWORD:
        logger.warning("GRAPH_RAG_ENABLED is true but NEO4J_PASSWORD is unset")
        return None
    store = GraphStore(
        uri=settings.NEO4J_URI,
        user=settings.NEO4J_USER,
        password=settings.NEO4J_PASSWORD,
        database=settings.NEO4J_DATABASE,
        timeout_seconds=settings.GRAPH_RAG_TIMEOUT_SECONDS,
    )
    return GraphExpander(store, settings)
