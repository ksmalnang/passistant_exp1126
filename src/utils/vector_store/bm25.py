"""BM25 vector helpers for Qdrant hybrid retrieval."""

import re
import threading
from typing import Any

from qdrant_client.http.models import SparseVector

from src.config import get_settings

BM25_MODEL_NAME = "Qdrant/bm25"
BM25_DISABLE_STEMMER = False

_BM25_EMBEDDERS: dict[tuple[str, bool, str | None], Any] = {}
_BM25_LOCK = threading.Lock()


class BM25VectorOperations:
    """Build Qdrant-compatible BM25 vectors for hybrid retrieval."""

    _BM25_MODEL_NAME = BM25_MODEL_NAME
    _BM25_DISABLE_STEMMER = BM25_DISABLE_STEMMER
    _TOKEN_PATTERN: re.Pattern[str]
    _RRF_RANK_CONSTANT: int
    _bm25_text_embedder: Any

    def _get_bm25_cache_signature(self) -> str:
        """Return the BM25 settings that affect retrieval behavior."""
        return f"{self._BM25_MODEL_NAME}|disable_stemmer={self._BM25_DISABLE_STEMMER}"

    def _get_bm25_text_embedder(self) -> Any:
        """Create and share the process-wide BM25 encoder so startup warm-up is reused."""
        embedder = getattr(self, "_bm25_text_embedder", None)
        if embedder is not None:
            return embedder

        cache_dir_setting = getattr(get_settings(), "FASTEMBED_CACHE_DIR", None)
        cache_dir = str(cache_dir_setting) if cache_dir_setting else None
        key = (self._BM25_MODEL_NAME, self._BM25_DISABLE_STEMMER, cache_dir)
        embedder = _BM25_EMBEDDERS.get(key)
        if embedder is None:
            with _BM25_LOCK:
                embedder = _BM25_EMBEDDERS.get(key)
                if embedder is None:
                    try:
                        from fastembed.sparse import SparseTextEmbedding
                    except ImportError as exc:
                        raise RuntimeError(
                            "FastEmbed BM25 support is not installed. "
                            "Install qdrant-client[fastembed]."
                        ) from exc

                    # Avoid English-specific stemming assumptions for mixed-language corpora.
                    embedder = SparseTextEmbedding(
                        model_name=self._BM25_MODEL_NAME,
                        disable_stemmer=self._BM25_DISABLE_STEMMER,
                        cache_dir=cache_dir,
                    )
                    _BM25_EMBEDDERS[key] = embedder
        self._bm25_text_embedder = embedder
        return embedder

    @staticmethod
    def _to_sparse_vector(embedding: Any) -> SparseVector | None:
        if embedding is None or len(embedding.indices) == 0:
            return None

        indices = (
            embedding.indices.tolist()
            if hasattr(embedding.indices, "tolist")
            else list(embedding.indices)
        )
        values = (
            embedding.values.tolist()
            if hasattr(embedding.values, "tolist")
            else list(embedding.values)
        )

        return SparseVector(indices=indices, values=values)

    def _build_bm25_vector(self, text: str, *, is_query: bool = False) -> SparseVector | None:
        """Encode text into a Qdrant-compatible BM25 vector."""
        if not self._TOKEN_PATTERN.findall(text):
            return None

        embedder = self._get_bm25_text_embedder()
        if is_query:
            embedding = next(embedder.query_embed(query=text), None)
        else:
            embedding = next(embedder.embed(documents=[text]), None)

        return self._to_sparse_vector(embedding)

    def _build_bm25_vectors(self, texts: list[str]) -> list[SparseVector | None]:
        """Encode document texts into Qdrant-compatible BM25 vectors in one batch."""
        results: list[SparseVector | None] = [None] * len(texts)
        valid_indices: list[int] = []
        valid_texts: list[str] = []
        for idx, text in enumerate(texts):
            if self._TOKEN_PATTERN.findall(text):
                valid_indices.append(idx)
                valid_texts.append(text)

        if not valid_texts:
            return results

        embedder = self._get_bm25_text_embedder()
        embeddings = embedder.embed(documents=valid_texts)
        for idx, embedding in zip(valid_indices, embeddings, strict=True):
            results[idx] = self._to_sparse_vector(embedding)
        return results

    def _rrf_weight(self, rank: int) -> float:
        """Return the Reciprocal Rank Fusion contribution for a 1-based rank."""
        return 1.0 / (self._RRF_RANK_CONSTANT + rank)


TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)
