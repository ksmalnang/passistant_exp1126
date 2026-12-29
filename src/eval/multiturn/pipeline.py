"""Stateful LangGraph execution and fixture replay for multi-turn evaluation."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from src.eval.console import reapply_eval_logging
from src.eval.multiturn.models import (
    ConversationResult,
    ConversationSample,
    TurnResult,
    TurnSample,
)
from src.eval.openrouter import (
    Usage,
    UsageTrackingChatModel,
    is_insufficient_credits_error,
    is_insufficient_credits_text,
)
from src.eval.pipeline import _chunk_record, strip_citations
from src.telemetry import current_run, end_run, start_run

logger = logging.getLogger(__name__)

UPSTREAM_FAILURE_REASON = "Skipped due to upstream turn pipeline failure"
# Matches _HISTORY_LIMIT = 6 messages (3 User/Assistant turns) in RouterNode and RetrievalNode.
_JUDGE_HISTORY_TURNS = 3


def build_turn_judge_input(
    prior_turns: Sequence[TurnResult],
    current_turn: TurnSample,
) -> str:
    """Build the question string passed to single-turn RAGAS judges for one turn.

    Never substitutes the pipeline's own `resolved_query` so query-rewrite errors
    remain visible in retrieval and answer scores.
    """
    if current_turn.standalone_query:
        return current_turn.standalone_query
    if not prior_turns:
        return current_turn.user_input

    window = prior_turns[-_JUDGE_HISTORY_TURNS:]
    lines: list[str] = []
    for previous in window:
        lines.append(f"User: {previous.turn.user_input}")
        lines.append(f"Assistant: {strip_citations(previous.response)}")
    history = "\n".join(lines)
    return f"Conversation history:\n{history}\n\nCurrent user question: {current_turn.user_input}"


def load_multiturn_fixtures(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load pre-computed multi-turn outputs from fixture JSON, a report JSON, or turns.jsonl."""
    if not path.exists():
        raise FileNotFoundError(f"Fixture file not found: {path}")

    if path.suffix.lower() == ".jsonl":
        return _load_turns_jsonl_fixtures(path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Multi-turn fixture file must be a JSON object")

    if payload.get("evaluation_type") == "multi_turn" and isinstance(
        payload.get("conversations"), list
    ):
        fixtures = {
            str(conv["id"]): list(conv.get("turns") or [])
            for conv in payload["conversations"]
            if isinstance(conv, dict) and isinstance(conv.get("id"), str)
        }
        logger.info("Loaded multi-turn fixtures for %d conversations from %s", len(fixtures), path)
        return fixtures

    fixtures = {}
    for conv_id, entry in payload.items():
        if isinstance(entry, dict) and isinstance(entry.get("turns"), list):
            fixtures[str(conv_id)] = list(entry["turns"])
        elif isinstance(entry, list):
            fixtures[str(conv_id)] = list(entry)
        else:
            raise ValueError(
                f"Fixture entry for {conv_id!r} must be a list of turns or an object with 'turns'"
            )
    logger.info("Loaded multi-turn fixtures for %d conversations from %s", len(fixtures), path)
    return fixtures


def _load_turns_jsonl_fixtures(path: Path) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError(
                f"{path}:{line_no}: turns.jsonl row must be an object with string 'id'"
            )
        turn_no = int(row.get("turn") or (len(grouped.get(row["id"], [])) + 1))
        final_chunks = [c for c in (row.get("final_chunks") or []) if isinstance(c, dict)]
        contexts = [str(c["text"]) for c in final_chunks if c.get("text")]
        chunk_records = [_chunk_record(chunk, in_context=True) for chunk in final_chunks]
        failures: dict[str, str] = {}
        if row.get("error"):
            failures["pipeline"] = str(row["error"])
        grouped.setdefault(row["id"], []).append(
            (
                turn_no,
                {
                    "question": row.get("question"),
                    "response": str(row.get("response") or ""),
                    "retrieved_contexts": contexts,
                    "retrieved_chunks": chunk_records,
                    "intent": row.get("intent"),
                    "resolved_query": row.get("resolved_query"),
                    "follow_up": row.get("follow_up"),
                    "citations": list(row.get("citations") or []),
                    "retrieval_warning": row.get("retrieval_warning"),
                    "graph_trace": dict(row.get("graph_trace") or {}),
                    "failures": failures,
                },
            )
        )
    fixtures = {
        conv_id: [item for _, item in sorted(entries, key=lambda pair: pair[0])]
        for conv_id, entries in grouped.items()
    }
    logger.info("Loaded turns.jsonl fixtures for %d conversations from %s", len(fixtures), path)
    return fixtures


def apply_multiturn_fixtures(
    conversations: list[ConversationSample],
    fixtures: dict[str, list[dict[str, Any]]],
) -> list[ConversationResult]:
    """Attach pre-recorded turn outputs to conversations, rejecting missing or misaligned turns."""
    missing = sorted(conv.id for conv in conversations if conv.id not in fixtures)
    if missing:
        raise ValueError(
            "Fixture mode needs turns per conversation in --fixture; missing: "
            + ", ".join(missing[:10])
        )

    results: list[ConversationResult] = []
    for conversation in conversations:
        raw_turns = fixtures[conversation.id]
        if len(raw_turns) != len(conversation.turns):
            raise ValueError(
                f"Fixture for {conversation.id!r} has {len(raw_turns)} turn(s), "
                f"expected {len(conversation.turns)}"
            )
        turn_results: list[TurnResult] = []
        for idx, (turn_sample, raw) in enumerate(
            zip(conversation.turns, raw_turns, strict=True), start=1
        ):
            if not isinstance(raw, dict):
                raise ValueError(f"Fixture {conversation.id!r} turn {idx} must be a JSON object")
            recorded_question = raw.get("question")
            if (
                isinstance(recorded_question, str)
                and recorded_question.strip()
                and _normalize_ws(recorded_question) != _normalize_ws(turn_sample.user_input)
            ):
                raise ValueError(
                    f"Fixture {conversation.id!r} turn {idx} question mismatch: "
                    f"fixture={recorded_question!r}, dataset={turn_sample.user_input!r}"
                )
            raw_failures = raw.get("failures") or {}
            failures: dict[str, str] = {}
            if isinstance(raw_failures, dict) and raw_failures.get("pipeline"):
                failures["pipeline"] = str(raw_failures["pipeline"])
            if raw.get("error") and "pipeline" not in failures:
                failures["pipeline"] = str(raw["error"])
            turn_results.append(
                TurnResult(
                    turn_index=idx,
                    turn=turn_sample,
                    response=str(raw.get("response") or ""),
                    retrieved_contexts=[
                        str(text) for text in (raw.get("retrieved_contexts") or [])
                    ],
                    retrieved_chunks=list(raw.get("retrieved_chunks") or []),
                    intent=raw.get("intent"),
                    resolved_query=raw.get("resolved_query"),
                    follow_up=raw.get("follow_up"),
                    citations=list(raw.get("citations") or []),
                    retrieval_warning=raw.get("retrieval_warning"),
                    graph_trace=dict(raw.get("graph_trace") or {}),
                    failures=failures,
                )
            )
        results.append(ConversationResult(conversation=conversation, turns=turn_results))
    return results


class _ObservedRetriever:
    """Delegate VectorStoreTools calls while capturing raw exceptions before RetrievalNode masks them."""

    def __init__(
        self,
        inner: Any,
        on_exception: Callable[[BaseException], None],
    ):
        self._inner = inner
        self._on_exception = on_exception

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def search_many(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return await self._inner.search_many(*args, **kwargs)
        except Exception as exc:
            self._on_exception(exc)
            raise

    async def rank_candidates(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return await self._inner.rank_candidates(*args, **kwargs)
        except Exception as exc:
            self._on_exception(exc)
            raise

    async def retain_current_chunks(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return await self._inner.retain_current_chunks(*args, **kwargs)
        except Exception as exc:
            self._on_exception(exc)
            raise

    async def fetch_chunks(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return await self._inner.fetch_chunks(*args, **kwargs)
        except Exception as exc:
            self._on_exception(exc)
            raise

    async def expand_neighbors(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return await self._inner.expand_neighbors(*args, **kwargs)
        except Exception as exc:
            self._on_exception(exc)
            raise


class _ObservedDecisionClient:
    """Wrap JevDecisionClient so HTTP 402/403 triggers fail-fast before fallback swallows it."""

    def __init__(
        self,
        inner: Any,
        on_credits_exhausted: Callable[[str], None] | None,
    ):
        self._inner = inner
        self._on_credits_exhausted = on_credits_exhausted

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def ask(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return await self._inner.ask(*args, **kwargs)
        except Exception as exc:
            if self._on_credits_exhausted is not None and is_insufficient_credits_error(exc):
                self._on_credits_exhausted(str(exc))
            raise

    async def ask_noul(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return await self._inner.ask_noul(*args, **kwargs)
        except Exception as exc:
            if self._on_credits_exhausted is not None and is_insufficient_credits_error(exc):
                self._on_credits_exhausted(str(exc))
            raise

    async def ask_choice(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return await self._inner.ask_choice(*args, **kwargs)
        except Exception as exc:
            if self._on_credits_exhausted is not None and is_insufficient_credits_error(exc):
                self._on_credits_exhausted(str(exc))
            raise


class MultiTurnLivePipeline:
    """Run the full LangGraph PASsistantAgent per conversation session."""

    def __init__(
        self,
        usage: Usage | None = None,
        on_credits_exhausted: Callable[[str], None] | None = None,
    ):
        self._usage = usage if usage is not None else Usage()
        self._on_credits_exhausted = on_credits_exhausted
        self._retriever: Any = None
        self._response_llm: Any = None
        self._rewrite_llm: Any = None
        self._citation_builder: Any = None
        self._decision_client: Any = None

    def initialize(self) -> None:
        """Initialise shared retriever and LLM handles once per evaluation run."""
        if self._retriever is not None and self._response_llm is not None:
            return
        # Pre-import src.agent once here because its module-level configure_logging()
        # overwrites root logging; reapply_eval_logging() immediately restores eval settings.
        import src.agent  # noqa: F401
        from src.clients.decision import get_decision_client
        from src.clients.llm import get_response_llm, get_rewrite_llm
        from src.config import get_settings
        from src.services.response_generation import CitationBuilder
        from src.utils.vector_store import VectorStoreTools

        reapply_eval_logging()

        response_llm = get_response_llm()
        if response_llm is None:
            raise RuntimeError(
                "Live multi-turn evaluation needs a response LLM. Set OPENAI_API_KEY "
                "(the OpenRouter key) so the pipeline generates real answers."
            )
        response_llm.streaming = False

        self._response_llm = response_llm
        self._rewrite_llm = get_rewrite_llm()
        self._retriever = VectorStoreTools()
        self._citation_builder = CitationBuilder(limit=get_settings().RETRIEVAL_TOP_K)
        try:
            self._decision_client = _ObservedDecisionClient(
                get_decision_client(), self._on_credits_exhausted
            )
        except ValueError:
            self._decision_client = None

        logger.info(
            "Multi-turn live pipeline ready: strategy=%s, top_k=%d",
            self._retriever.retrieval_strategy,
            self._citation_builder.limit,
        )

    async def run_one(self, conversation: ConversationSample) -> ConversationResult:
        """Execute all scripted turns sequentially inside one isolated LangGraph session."""
        self.initialize()
        session_id = f"eval-{conversation.id}-{uuid.uuid4().hex[:8]}"
        turn_trace: dict[str, Any] = {}
        agent = self._build_session_agent(session_id, turn_trace)

        turn_results: list[TurnResult] = []
        for idx, turn_sample in enumerate(conversation.turns, start=1):
            turn_trace.clear()
            started = time.perf_counter()
            run_token = start_run(run_id=f"{session_id}-t{idx}", session_id=session_id)
            caught_exc: Exception | None = None
            state: Any = None
            try:
                state = await agent.chat_with_state(turn_sample.user_input)
            except Exception as exc:
                caught_exc = exc
                self._record_exception(turn_trace, exc)
            finally:
                self._harvest_decision_usage()
                end_run(run_token)

            raw_error = turn_trace.get("raw_error") or (state.error if state is not None else None)
            if raw_error is None and caught_exc is not None:
                raw_error = str(caught_exc)
            if raw_error and is_insufficient_credits_text(str(raw_error)):
                self._notify_credits_exhausted(turn_trace, str(raw_error))

            if raw_error:
                logger.debug(
                    "Multi-turn pipeline failed on %s turn %d after %.1fs: %s",
                    conversation.id,
                    idx,
                    time.perf_counter() - started,
                    raw_error,
                )
                turn_results.append(
                    self._build_turn_result(
                        idx,
                        turn_sample,
                        state,
                        turn_trace,
                        failures={"pipeline": str(raw_error)},
                    )
                )
                for remaining_idx, remaining_turn in enumerate(
                    conversation.turns[idx:], start=idx + 1
                ):
                    turn_results.append(
                        TurnResult(
                            turn_index=remaining_idx,
                            turn=remaining_turn,
                            response="",
                            retrieved_contexts=[],
                            failures={"pipeline": UPSTREAM_FAILURE_REASON},
                        )
                    )
                break

            turn_results.append(
                self._build_turn_result(idx, turn_sample, state, turn_trace, failures={})
            )

        return ConversationResult(
            conversation=conversation,
            turns=turn_results,
            session_id=session_id,
        )

    def _build_session_agent(self, session_id: str, turn_trace: dict[str, Any]) -> Any:
        from src.agent import PASsistantAgent
        from src.graphs.checkpointing import create_checkpointer
        from src.graphs.workflow import WorkflowNodes, compile_app
        from src.services.followup import JevFollowUpClassifier
        from src.services.intent import IntentClassifier
        from src.services.response_generation import (
            ResponseContextBuilder,
            ResponseGenerationService,
        )
        from src.utils.nodes import ErrorHandlerNode, ResponseNode, RetrievalNode, RouterNode

        usage = self._usage
        on_credits = self._on_credits_exhausted
        record_raw_error = lambda msg: self._record_raw_error(turn_trace, msg)  # noqa: E731
        record_exc = lambda exc: self._record_exception(turn_trace, exc)  # noqa: E731

        rewrite_provider = (
            (
                lambda: UsageTrackingChatModel(
                    self._rewrite_llm, usage, on_credits_exhausted=on_credits
                )
            )
            if self._rewrite_llm is not None
            else (lambda: None)
        )
        response_provider = lambda: UsageTrackingChatModel(  # noqa: E731
            self._response_llm, usage, on_credits_exhausted=on_credits
        )

        class _ObservedRouter(RouterNode):
            async def run(self, state: Any) -> dict[str, Any]:
                try:
                    update = await super().run(state)
                except Exception as exc:
                    record_exc(exc)
                    raise
                if update.get("error"):
                    record_raw_error(str(update["error"]))
                return update

        class _ObservedRetrieval(RetrievalNode):
            async def run(self, state: Any) -> dict[str, Any]:
                if state.requires_retrieval and state.retrieval_query:
                    turn_trace["retrieval_called"] = True
                update = await super().run(state)
                if "resolved_query" in update:
                    turn_trace["resolved_query"] = update.get("resolved_query")
                if update.get("error"):
                    record_raw_error(str(update["error"]))
                return update

            async def _resolve_follow_up(self, *args: Any, **kwargs: Any) -> bool:
                verdict = await super()._resolve_follow_up(*args, **kwargs)
                turn_trace["follow_up"] = verdict
                return verdict

            def _merge_results(self, current: Any, incoming: Any, query_variant: Any) -> Any:
                ranked = super()._merge_results(current, incoming, query_variant)
                turn_trace["primary_chunks"] = ranked[: self.top_k]
                return ranked

        class _ObservedContext(ResponseContextBuilder):
            def build(self, state: Any, chunks: list[dict[str, Any]] | None = None) -> str:
                turn_trace["final_chunks"] = list(chunks or [])
                return super().build(state, chunks)

        class _ObservedErrorHandler(ErrorHandlerNode):
            def run(self, state: Any) -> dict[str, Any]:
                if state.error:
                    record_raw_error(str(state.error))
                return super().run(state)

        intent_classifier = IntentClassifier(
            llm_provider=rewrite_provider,
            decision_client=self._decision_client,
        )
        follow_up_classifier = JevFollowUpClassifier(decision_client=self._decision_client)
        response_service = ResponseGenerationService(
            context_builder=_ObservedContext(),
            citation_builder=self._citation_builder,
            llm_provider=response_provider,
        )
        graph = compile_app(
            checkpointer=create_checkpointer(),
            nodes=WorkflowNodes(
                router=_ObservedRouter(classifier=intent_classifier),
                retrieval=_ObservedRetrieval(
                    retriever=_ObservedRetriever(self._retriever, record_exc),
                    llm_provider=rewrite_provider,
                    follow_up_classifier=follow_up_classifier,
                ),
                response=ResponseNode(service=response_service),
                error_handler=_ObservedErrorHandler(),
            ),
        )
        return PASsistantAgent(session_id=session_id, app_factory=lambda **_: graph)

    def _build_turn_result(
        self,
        turn_index: int,
        turn_sample: TurnSample,
        state: Any,
        turn_trace: dict[str, Any],
        *,
        failures: dict[str, str],
    ) -> TurnResult:
        retrieval_called = bool(turn_trace.get("retrieval_called"))
        retrieved_raw = list(state.retrieved_chunks) if state is not None else []
        final_chunks = turn_trace.get("final_chunks")
        if final_chunks is None and retrieved_raw and self._citation_builder is not None:
            final_chunks = self._citation_builder.with_citation_ids(retrieved_raw)
        final_chunks = list(final_chunks or [])

        cited_ids = {
            chunk.get("chunk_id") for chunk in final_chunks if chunk.get("chunk_id") is not None
        }
        cited_objs = {id(chunk) for chunk in final_chunks}
        pool = retrieved_raw or final_chunks
        chunk_records = [
            _chunk_record(
                chunk,
                in_context=(
                    id(chunk) in cited_objs
                    or (chunk.get("chunk_id") is not None and chunk.get("chunk_id") in cited_ids)
                ),
            )
            for chunk in pool
        ]
        contexts = [text for chunk in final_chunks if (text := str(chunk.get("text") or ""))]
        citations = (
            [citation.model_dump(mode="json") for citation in state.citations]
            if state is not None
            else []
        )
        response_text = "" if failures else str((state.draft_response if state else "") or "")
        return TurnResult(
            turn_index=turn_index,
            turn=turn_sample,
            response=response_text,
            retrieved_contexts=contexts,
            retrieved_chunks=chunk_records,
            intent=state.current_intent if state is not None else None,
            resolved_query=turn_trace.get("resolved_query") if retrieval_called else None,
            follow_up=turn_trace.get("follow_up") if retrieval_called else None,
            citations=citations,
            retrieval_warning=state.retrieval_warning if state is not None else None,
            graph_trace=dict(state.graph_trace) if state is not None else {},
            failures=failures,
        )

    def _harvest_decision_usage(self) -> None:
        run = current_run()
        if run is None:
            return
        # Read run.tokens directly (before summary() folds usage_callback) so only Jev
        # Decisions API calls are added and LangChain LLM tokens are never double-counted.
        for model, totals in run.tokens.items():
            self._usage.record_decision(
                input_tokens=int(totals.get("input", 0) or 0),
                output_tokens=int(totals.get("output", 0) or 0),
                cost=float(totals.get("cost", 0.0) or 0.0),
                calls=int(run.call_counts.get(model, 1)),
            )

    def _notify_credits_exhausted(self, turn_trace: dict[str, Any], message: str) -> None:
        if self._on_credits_exhausted is not None and not turn_trace.get("credits_notified"):
            turn_trace["credits_notified"] = True
            self._on_credits_exhausted(message)

    def _record_raw_error(self, turn_trace: dict[str, Any], message: str) -> None:
        if message:
            turn_trace.setdefault("raw_error", message)
            if is_insufficient_credits_text(message):
                self._notify_credits_exhausted(turn_trace, message)

    def _record_exception(self, turn_trace: dict[str, Any], exc: BaseException) -> None:
        turn_trace.setdefault("raw_error", str(exc))
        if is_insufficient_credits_error(exc):
            self._notify_credits_exhausted(turn_trace, str(exc))


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())
