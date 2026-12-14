"""Produce per-sample responses and contexts for evaluation."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.eval.models import DatasetSample, SampleResult
from src.eval.openrouter import (
    Usage,
    UsageTrackingChatModel,
    is_insufficient_credits_error,
    is_insufficient_credits_text,
)
from src.eval.progress import Progress

logger = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[\d+\]")
_EMPHASIS_RE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_SOURCES_SECTION_RE = re.compile(
    r"\n\s*(?:Sources|Sumber|References|Daftar Pustaka|Referensi)\s*:.*$",
    re.IGNORECASE | re.DOTALL,
)


def strip_citations(text: str) -> str:
    """Remove inline citation markers, emphasis wrappers, and trailing sources before scoring."""
    without_sources = _SOURCES_SECTION_RE.sub("", text)
    without_emphasis = _EMPHASIS_RE.sub(lambda m: m.group(1) or m.group(2) or "", without_sources)
    return _CITATION_RE.sub("", without_emphasis).strip()


def load_fixtures(path: Path) -> dict[str, dict[str, Any]]:
    """Load pre-computed responses keyed by sample id."""
    import json

    if not path.exists():
        raise FileNotFoundError(f"Fixture file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Fixture file must be a JSON object mapping sample ids to outputs")
    logger.info("Loaded fixtures for %d samples from %s", len(payload), path)
    return payload


def apply_fixtures(
    samples: list[DatasetSample],
    fixtures: dict[str, dict[str, Any]],
) -> list[SampleResult]:
    """Build results from a responses file; the testset itself stores no answers."""
    missing = sorted(sample.id for sample in samples if sample.id not in fixtures)
    if missing:
        raise ValueError(
            "Fixture mode needs a response per sample in --fixture; missing: "
            + ", ".join(missing[:10])
        )

    results: list[SampleResult] = []
    for sample in samples:
        fixture = fixtures[sample.id]
        if not isinstance(fixture, dict):
            raise ValueError(f"Fixture for {sample.id} must be a JSON object")
        results.append(
            SampleResult(
                sample=sample,
                response=str(fixture.get("response") or ""),
                retrieved_contexts=[
                    str(text) for text in (fixture.get("retrieved_contexts") or [])
                ],
            )
        )
    return results


class LivePipeline:
    """Run the project's retrieval and response pipeline for each sample."""

    def __init__(
        self,
        usage: Usage | None = None,
        on_credits_exhausted: Callable[[str], None] | None = None,
    ):
        self._usage = usage if usage is not None else Usage()
        self._on_credits_exhausted = on_credits_exhausted
        self._retrieval_node: Any = None
        self._citation_builder: Any = None
        self._response_service: Any = None

    def initialize(self) -> None:
        """Initialise retrieval and response services once per run."""
        if self._response_service is not None:
            return
        self._initialize()

    async def run(self, samples: list[DatasetSample]) -> list[SampleResult]:
        self.initialize()
        progress = Progress(len(samples), "pipeline")
        results: list[SampleResult] = []
        for sample in samples:
            try:
                results.append(await self.run_one(sample))
            finally:
                progress.advance(sample.id)
        return results

    async def run_one(self, sample: DatasetSample) -> SampleResult:
        """Run retrieval and response generation for a single sample."""
        self.initialize()
        started_at = time.perf_counter()
        try:
            return await self._run_sample(sample)
        except Exception as exc:
            if self._on_credits_exhausted is not None and is_insufficient_credits_error(exc):
                self._on_credits_exhausted(str(exc))
            logger.warning(
                "Pipeline failed for %s after %.1fs: %s",
                sample.id,
                time.perf_counter() - started_at,
                exc,
            )
            return SampleResult(
                sample=sample,
                response="",
                retrieved_contexts=[],
                failures={"pipeline": str(exc)},
            )

    def _initialize(self) -> None:
        from src.clients.llm import get_response_llm, get_rewrite_llm
        from src.services.response_generation import CitationBuilder, ResponseGenerationService
        from src.utils.nodes.retrieval import RetrievalNode
        from src.utils.vector_store import VectorStoreTools

        llm = get_response_llm()
        if llm is None:
            raise RuntimeError(
                "Live evaluation needs a response LLM. Set OPENAI_API_KEY (the OpenRouter key) "
                "so the pipeline generates real answers instead of its fallback text."
            )
        # Evaluation aggregates the final text; a stalled stream must not hang the run.
        llm.streaming = False
        retriever = VectorStoreTools()
        rewrite_llm = get_rewrite_llm()
        self._retrieval_node = RetrievalNode(
            retriever=retriever,
            llm_provider=(
                (
                    lambda: UsageTrackingChatModel(
                        rewrite_llm,
                        self._usage,
                        on_credits_exhausted=self._on_credits_exhausted,
                    )
                )
                if rewrite_llm is not None
                else (lambda: None)
            ),
        )
        self._citation_builder = CitationBuilder(limit=self._retrieval_node.top_k)
        provider = lambda: UsageTrackingChatModel(  # noqa: E731
            llm,
            self._usage,
            on_credits_exhausted=self._on_credits_exhausted,
        )
        self._response_service = ResponseGenerationService(
            citation_builder=self._citation_builder,
            llm_provider=provider,
        )
        logger.info(
            "Live pipeline ready: strategy=%s, top_k=%d, graph=%s",
            retriever.retrieval_strategy,
            self._retrieval_node.top_k,
            self._retrieval_node.graph_expander is not None,
        )

    async def _run_sample(self, sample: DatasetSample) -> SampleResult:
        from langchain_core.messages import HumanMessage

        from src.graphs.workflow import build_fallback_response
        from src.utils.state import AgentState

        state = AgentState(
            messages=[HumanMessage(content=sample.user_input)],
            requires_retrieval=True,
            retrieval_query=sample.user_input,
            current_intent="query_document",
        )
        state = state.model_copy(update=await self._retrieval_node.run(state))
        chunk_records = [_chunk_record(chunk) for chunk in state.retrieved_chunks]
        if state.error:
            if self._on_credits_exhausted is not None and is_insufficient_credits_text(state.error):
                self._on_credits_exhausted(state.error)
            return SampleResult(
                sample=sample,
                response="",
                retrieved_contexts=[],
                retrieved_chunks=chunk_records,
                failures={"pipeline": state.error},
            )

        if not state.retrieved_chunks:
            fallback = build_fallback_response(state)
            return SampleResult(
                sample=sample,
                response=fallback.get("draft_response") or "",
                retrieved_contexts=[],
                retrieved_chunks=[],
            )

        cited_chunks = self._citation_builder.with_citation_ids(state.retrieved_chunks)
        contexts = [text for chunk in cited_chunks if (text := str(chunk.get("text") or ""))]
        response = await self._response_service.agenerate(state)
        if response.get("error"):
            error_text = str(response["error"])
            if self._on_credits_exhausted is not None and is_insufficient_credits_text(error_text):
                self._on_credits_exhausted(error_text)
            return SampleResult(
                sample=sample,
                response="",
                retrieved_contexts=contexts,
                retrieved_chunks=chunk_records,
                failures={"pipeline": error_text},
            )
        return SampleResult(
            sample=sample,
            response=response.get("draft_response") or "",
            retrieved_contexts=contexts,
            retrieved_chunks=chunk_records,
        )


def _chunk_record(chunk: dict[str, Any]) -> dict[str, Any]:
    locations = chunk.get("source_locations") or [{}]
    return {
        "chunk_id": chunk.get("chunk_id"),
        "filename": chunk.get("filename"),
        "page": locations[0].get("page"),
        "score": chunk.get("score"),
        "reranker_score": chunk.get("reranker_score"),
        "vector_score": chunk.get("vector_score"),
        "bm25_score": chunk.get("bm25_score"),
        "origin": chunk.get("origin", "vector"),
        "graph_entities": chunk.get("graph_entities", []),
    }
