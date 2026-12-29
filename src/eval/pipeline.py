"""Produce per-sample responses and contexts for evaluation."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.eval.console import RunTracker, reapply_eval_logging
from src.eval.models import DatasetSample, SampleResult
from src.eval.openrouter import (
    Usage,
    UsageTrackingChatModel,
    is_insufficient_credits_error,
    is_insufficient_credits_text,
)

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
    """Load pre-computed responses keyed by sample id from a fixture or report JSON."""
    import json

    if not path.exists():
        raise FileNotFoundError(f"Fixture file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Fixture file must be a JSON object mapping sample ids to outputs")
    if isinstance(payload.get("samples"), list) and "run" in payload:
        fixtures = {
            str(sample["id"]): {
                "response": sample.get("response") or "",
                "retrieved_contexts": list(sample.get("retrieved_contexts") or []),
                "retrieved_chunks": list(sample.get("retrieved_chunks") or []),
            }
            for sample in payload["samples"]
            if isinstance(sample, dict) and isinstance(sample.get("id"), str)
        }
        logger.info("Loaded fixtures for %d samples from report %s", len(fixtures), path)
        return fixtures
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
                retrieved_chunks=list(fixture.get("retrieved_chunks") or []),
            )
        )
    return results


class LivePipeline:
    """Run the project's retrieval and response pipeline for each sample."""

    def __init__(
        self,
        usage: Usage | None = None,
        on_credits_exhausted: Callable[[str], None] | None = None,
        *,
        generate_responses: bool = True,
    ):
        self._usage = usage if usage is not None else Usage()
        self._on_credits_exhausted = on_credits_exhausted
        self._generate_responses = generate_responses
        self._retrieval_node: Any = None
        self._citation_builder: Any = None
        self._response_service: Any = None

    def initialize(self, *, generate_responses: bool | None = None) -> None:
        """Initialise retrieval and (optionally) response services once per run."""
        should_generate = (
            self._generate_responses if generate_responses is None else generate_responses
        )
        if self._retrieval_node is not None and (
            not should_generate or self._response_service is not None
        ):
            return
        self._initialize(generate_responses=should_generate)

    async def run(self, samples: list[DatasetSample]) -> list[SampleResult]:
        self.initialize(generate_responses=True)
        results: list[SampleResult] = []
        with RunTracker(len(samples), "capture", usage=self._usage) as tracker:
            for sample in samples:
                started = time.perf_counter()
                result = await self.run_one(sample, generate_responses=True)
                results.append(result)
                tracker.record_capture(
                    sample.id,
                    elapsed=time.perf_counter() - started,
                    context_count=len(result.retrieved_contexts),
                    failure=result.failures.get("pipeline"),
                )
        return results

    async def run_one(
        self,
        sample: DatasetSample,
        *,
        generate_responses: bool | None = None,
    ) -> SampleResult:
        """Run retrieval and optionally response generation for a single sample."""
        should_generate = (
            self._generate_responses if generate_responses is None else generate_responses
        )
        self.initialize(generate_responses=should_generate)
        started_at = time.perf_counter()
        try:
            return await self._run_sample(sample, generate_responses=should_generate)
        except Exception as exc:
            if self._on_credits_exhausted is not None and is_insufficient_credits_error(exc):
                self._on_credits_exhausted(str(exc))
            logger.debug(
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

    def _initialize(self, *, generate_responses: bool = True) -> None:
        from src.clients.llm import get_response_llm, get_rewrite_llm
        from src.services.response_generation import CitationBuilder, ResponseGenerationService
        from src.utils.nodes.retrieval import RetrievalNode
        from src.utils.vector_store import VectorStoreTools

        llm = None
        if generate_responses:
            llm = get_response_llm()
            if llm is None:
                raise RuntimeError(
                    "Live evaluation needs a response LLM. Set OPENAI_API_KEY (the OpenRouter key) "
                    "so the pipeline generates real answers instead of its fallback text."
                )
            # Evaluation aggregates the final text; a stalled stream must not hang the run.
            llm.streaming = False

        if self._retrieval_node is None:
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
            logger.info(
                "Live pipeline ready: strategy=%s, top_k=%d, graph=%s",
                retriever.retrieval_strategy,
                self._retrieval_node.top_k,
                self._retrieval_node.graph_expander is not None,
            )

        if generate_responses and self._response_service is None:
            provider = lambda: UsageTrackingChatModel(  # noqa: E731
                llm,
                self._usage,
                on_credits_exhausted=self._on_credits_exhausted,
            )
            self._response_service = ResponseGenerationService(
                citation_builder=self._citation_builder,
                llm_provider=provider,
            )
        reapply_eval_logging()

    async def _run_sample(
        self,
        sample: DatasetSample,
        *,
        generate_responses: bool = True,
    ) -> SampleResult:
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
        if state.error:
            if self._on_credits_exhausted is not None and is_insufficient_credits_text(state.error):
                self._on_credits_exhausted(state.error)
            return SampleResult(
                sample=sample,
                response="",
                retrieved_contexts=[],
                retrieved_chunks=[_chunk_record(chunk) for chunk in state.retrieved_chunks],
                failures={"pipeline": state.error},
            )

        if not state.retrieved_chunks:
            fallback_text = (
                build_fallback_response(state).get("draft_response") or ""
                if generate_responses
                else ""
            )
            return SampleResult(
                sample=sample,
                response=fallback_text,
                retrieved_contexts=[],
                retrieved_chunks=[],
            )

        cited_chunks = self._citation_builder.with_citation_ids(state.retrieved_chunks)
        cited_keys = {id(chunk) for chunk in cited_chunks}
        # with_citation_ids shallow-copies chunks, so match by chunk_id/index to flag in_context.
        cited_ids = {
            chunk.get("chunk_id") for chunk in cited_chunks if chunk.get("chunk_id") is not None
        }
        chunk_records = [
            _chunk_record(
                chunk,
                in_context=(
                    id(chunk) in cited_keys
                    or (chunk.get("chunk_id") is not None and chunk.get("chunk_id") in cited_ids)
                ),
            )
            for chunk in state.retrieved_chunks
        ]
        contexts = [text for chunk in cited_chunks if (text := str(chunk.get("text") or ""))]
        if not generate_responses:
            return SampleResult(
                sample=sample,
                response="",
                retrieved_contexts=contexts,
                retrieved_chunks=chunk_records,
            )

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


def _chunk_record(chunk: dict[str, Any], *, in_context: bool = False) -> dict[str, Any]:
    locations = chunk.get("source_locations") or [{}]
    record: dict[str, Any] = {
        "chunk_id": chunk.get("chunk_id"),
        "document_id": chunk.get("document_id"),
        "filename": chunk.get("filename"),
        "page": locations[0].get("page"),
        "start_char": chunk.get("start_char"),
        "end_char": chunk.get("end_char"),
        "score": chunk.get("score"),
        "reranker_score": chunk.get("reranker_score"),
        "vector_score": chunk.get("vector_score"),
        "bm25_score": chunk.get("bm25_score"),
        "origin": chunk.get("origin", "vector"),
        "graph_entities": chunk.get("graph_entities", []),
    }
    if in_context:
        record["in_context"] = True
    return record
