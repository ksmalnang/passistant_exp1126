"""Service helpers shared across route modules."""

import asyncio
import logging
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from typing import Any

from fastapi import UploadFile
from langchain_core.messages import AIMessage

from src.agent import PASsistantAgent
from src.api.helpers import create_document_processor
from src.api.models import (
    ChatCancelResponse,
    ChatResponse,
    ChatRunStatus,
    ChatStreamEvent,
    DocumentIngestionResponse,
)
from src.api.sessions import session_manager
from src.config.logging import reset_log_context, set_log_context
from src.guardrails.output_guard import OutputGuard
from src.guardrails.refusal import generate_refusal
from src.services.contracts import AgentStreamUpdate, ChatAgent, DocumentProcessor, SessionManager
from src.telemetry import current_run, end_run, start_run
from src.utils.messages import message_text
from src.utils.nodes.error_handler import CHAT_FAILURE_MESSAGE, safe_error_message

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Small pure helpers
# --------------------------------------------------------------------------- #
def _assistant_text(state: Any) -> str | None:
    """Latest explicit assistant text in a workflow state, or None."""
    if getattr(state, "draft_response", None):
        return str(state.draft_response)
    for message in reversed(getattr(state, "messages", None) or []):
        if isinstance(message, AIMessage):
            return message_text(message.content)
    return None


def _response_text(state: Any) -> str:
    """Final reply text, falling back to the last message of any kind."""
    text = _assistant_text(state)
    if text is not None:
        return text
    messages = getattr(state, "messages", None) or []
    if messages:
        return message_text(messages[-1].content)
    return "I processed your request but have no response to provide."


def _citations(state: Any) -> list[Any]:
    return list(getattr(state, "citations", None) or [])


def _stage_label(stage: str | None) -> str:
    if not stage:
        return "Processing request"
    return stage.replace("_", " ").strip().title()


def _cursor_sequence(event_id: str, run_id: str) -> int:
    """Return zero when the cursor cannot identify an event for this run."""
    if not isinstance(event_id, str):
        return 0
    prefix, _, sequence = event_id.rpartition(":")
    if prefix != run_id:
        return 0
    try:
        number = int(sequence)
    except ValueError:
        return 0
    return number if str(number) == sequence else 0


# --------------------------------------------------------------------------- #
# Chat
# --------------------------------------------------------------------------- #
class ChatRunNotFoundError(LookupError):
    """No retained run exists for the requested thread."""


class ChatRunMismatchError(ValueError):
    """A stale Stop request targeted a different run in the same thread."""


class ChatRunCancelledError(RuntimeError):
    """A non-streaming request was stopped before its answer completed."""


class ChatRunFailedError(RuntimeError):
    """A chat request failed with a client-safe error message."""


class ChatRunResumeError(LookupError):
    """The requested stream cursor is invalid or no longer retained."""


class ChatRunConflictError(RuntimeError):
    """Another chat run with a different prompt is already active for this thread."""


@dataclass(slots=True)
class _RunStreamState:
    """Shared replay state for a streamed run."""

    thread_id: str
    run_id: str
    message: str = ""
    task: asyncio.Task[None] | None = None
    events: list[ChatStreamEvent] = field(default_factory=list)
    subscribers: set[asyncio.Queue[ChatStreamEvent | None]] = field(default_factory=set)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    sequence: int = 0
    started: asyncio.Event = field(default_factory=asyncio.Event)
    cancel_requested: bool = False
    status: ChatRunStatus = "running"
    streaming: bool = True
    preclassified_intent: str | None = None
    response: ChatResponse | None = None
    failure_message: str | None = None


class ChatRouteService:
    """Coordinate chat API requests with session-backed agents."""

    def __init__(self, session_manager: SessionManager):
        self._session_manager = session_manager
        self._active_runs: dict[str, _RunStreamState] = {}
        self._run_lock = asyncio.Lock()

    async def get_recent_history(
        self,
        thread_id: str | None,
        *,
        limit: int = 6,
    ) -> str | None:
        """Read recent conversation history for an existing session without creating one."""
        if not thread_id:
            return None
        agent = self._session_manager.get(thread_id)
        if isinstance(agent, PASsistantAgent):
            return await agent.aget_history(limit=limit)
        return None

    async def handle_chat_message(
        self,
        message: str,
        thread_id: str | None = None,
        *,
        intent: str | None = None,
    ) -> ChatResponse:
        """Send a plain chat message to an agent session."""
        return await self._chat(message, thread_id, intent=intent)

    async def handle_guardrail_refusal(
        self,
        *,
        reason: str,
        message: str,
        thread_id: str | None = None,
    ) -> ChatResponse:
        """Return a short isolated refusal without starting a RAG workflow."""
        refusal = await generate_refusal(reason, message)
        return ChatResponse(
            response=refusal,
            thread_id=thread_id or str(uuid.uuid4()),
            intent="general_chat",
            documents_processed=0,
            citations=[],
        )

    async def stream_guardrail_refusal(
        self,
        *,
        reason: str,
        message: str,
        thread_id: str | None = None,
    ) -> AsyncIterator[ChatStreamEvent]:
        """Emit a standard completed stream containing the short isolated refusal."""
        active_thread_id = thread_id or str(uuid.uuid4())
        run_id = str(uuid.uuid4())
        refusal = await generate_refusal(reason, message)

        yield ChatStreamEvent(
            event_id=f"{run_id}:1",
            event_type="run.started",
            thread_id=active_thread_id,
            run_id=run_id,
            timestamp=datetime.now(UTC),
            sequence=1,
            data={"message": "user request accepted", "resume_supported": False},
        )
        yield ChatStreamEvent(
            event_id=f"{run_id}:2",
            event_type="message.delta",
            thread_id=active_thread_id,
            run_id=run_id,
            timestamp=datetime.now(UTC),
            sequence=2,
            data={"text": refusal, "index": len(refusal)},
        )
        yield ChatStreamEvent(
            event_id=f"{run_id}:3",
            event_type="run.completed",
            thread_id=active_thread_id,
            run_id=run_id,
            timestamp=datetime.now(UTC),
            sequence=3,
            data={
                "response": refusal,
                "intent": "general_chat",
                "documents_processed": 0,
                "citations": [],
            },
        )

    def stream_chat_message(
        self,
        message: str,
        thread_id: str | None = None,
        last_event_id: str | None = None,
        *,
        intent: str | None = None,
    ) -> AsyncIterator[ChatStreamEvent]:
        """Start or resume a streamed chat run."""
        return self._stream(message, thread_id, last_event_id, intent=intent)

    def encode_sse_event(self, event: ChatStreamEvent) -> str:
        """Encode a stream event as one SSE frame."""
        return (
            f"id: {event.event_id}\nevent: {event.event_type}\ndata: {event.model_dump_json()}\n\n"
        )

    async def _chat(
        self,
        message: str,
        thread_id: str | None,
        *,
        intent: str | None = None,
    ) -> ChatResponse:
        run = await self._start_or_resume_run(
            message=message,
            thread_id=thread_id,
            last_event_id=None,
            streaming=False,
            intent=intent,
        )
        await run.done.wait()
        if run.status == "cancelled":
            raise ChatRunCancelledError(f"Chat run '{run.run_id}' was cancelled.")
        if run.status == "failed":
            raise ChatRunFailedError(run.failure_message or CHAT_FAILURE_MESSAGE)
        assert run.response is not None
        return run.response

    async def cancel_run(self, thread_id: str, run_id: str | None = None) -> ChatCancelResponse:
        """Stop the current run once and wait for its cleanup and terminal event."""
        async with self._run_lock:
            run = self._active_runs.get(thread_id)
            if run is None:
                raise ChatRunNotFoundError(f"No chat run found for thread '{thread_id}'.")
            if run_id is not None and run.run_id != run_id:
                raise ChatRunMismatchError(
                    "The requested run is no longer current for this thread."
                )
            should_cancel = not run.done.is_set() and not run.cancel_requested
            if should_cancel:
                run.cancel_requested = True

        if should_cancel:
            # Cancelling a task before its coroutine starts would skip its
            # finally block. Let it enter first so cleanup always runs.
            await run.started.wait()
            if not run.done.is_set() and run.task is not None:
                run.task.cancel()
        await run.done.wait()
        assert run.status != "running"
        return ChatCancelResponse(thread_id=run.thread_id, run_id=run.run_id, status=run.status)

    async def _stream(
        self,
        message: str,
        thread_id: str | None,
        last_event_id: str | None,
        *,
        intent: str | None = None,
    ) -> AsyncIterator[ChatStreamEvent]:
        try:
            run_state = await self._start_or_resume_run(
                message=message,
                thread_id=thread_id,
                last_event_id=last_event_id,
                intent=intent,
            )
        except ChatRunResumeError as exc:
            run_id = str(uuid.uuid4())
            yield ChatStreamEvent(
                event_id=f"{run_id}:1",
                event_type="run.failed",
                thread_id=thread_id or "",
                run_id=run_id,
                timestamp=datetime.now(UTC),
                sequence=1,
                data={"code": "RESUME_UNAVAILABLE", "message": str(exc), "retryable": False},
            )
            return
        except ChatRunConflictError as exc:
            run_id = str(uuid.uuid4())
            yield ChatStreamEvent(
                event_id=f"{run_id}:1",
                event_type="run.failed",
                thread_id=thread_id or "",
                run_id=run_id,
                timestamp=datetime.now(UTC),
                sequence=1,
                data={"code": "RUN_IN_PROGRESS", "message": str(exc), "retryable": True},
            )
            return
        sequence = _cursor_sequence(last_event_id, run_state.run_id) if last_event_id else 0
        async with aclosing(self._subscribe_to_run(run_state, sequence)) as events:
            async for event in events:
                yield event

    async def _start_or_resume_run(
        self,
        *,
        message: str,
        thread_id: str | None,
        last_event_id: str | None,
        streaming: bool = True,
        intent: str | None = None,
    ) -> _RunStreamState:
        """Return an existing resumable run or start a new one."""
        async with self._run_lock:
            if last_event_id is not None:
                retained = self._active_runs.get(thread_id) if thread_id is not None else None
                if retained is not None and (
                    0 < _cursor_sequence(last_event_id, retained.run_id) <= retained.sequence
                ):
                    self._session_manager.get_or_create(retained.thread_id)
                    return retained
                raise ChatRunResumeError("This stream can no longer be resumed.")

            agent, active_thread_id = self._session_manager.get_or_create(
                thread_id, protected=self._running_threads()
            )
            self._discard_evicted_runs()
            existing = self._active_runs.get(active_thread_id)
            if existing is not None and not existing.done.is_set():
                if existing.message == message:
                    return existing
                raise ChatRunConflictError(
                    f"A chat run is already in progress for thread '{active_thread_id}'."
                )

            run_state = _RunStreamState(
                thread_id=active_thread_id,
                run_id=str(uuid.uuid4()),
                message=message,
                streaming=streaming,
                preclassified_intent=intent,
            )
            self._active_runs[active_thread_id] = run_state
            run_state.task = asyncio.create_task(
                self._produce_run_events(run_state=run_state, agent=agent, message=message)
            )
            return run_state

    async def aclose(self) -> None:
        """Cancel and drain active chat tasks during application shutdown."""
        async with self._run_lock:
            active = [
                run
                for run in self._active_runs.values()
                if run.task is not None and not run.task.done()
            ]
            for run in active:
                run.cancel_requested = True

        tasks: list[asyncio.Task[None]] = []
        for run in active:
            await run.started.wait()
            if run.task is not None and not run.task.done():
                run.task.cancel()
                tasks.append(run.task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _running_threads(self) -> set[str]:
        return {thread for thread, run in self._active_runs.items() if not run.done.is_set()}

    def _discard_evicted_runs(self) -> None:
        for thread in tuple(self._active_runs):
            if not self._session_manager.contains(thread):
                del self._active_runs[thread]

    async def _subscribe_to_run(
        self, run_state: _RunStreamState, last_sequence: int
    ) -> AsyncGenerator[ChatStreamEvent, None]:
        """Replay buffered events, then stream live ones."""
        replay = [e for e in run_state.events if e.sequence > last_sequence]

        queue: asyncio.Queue[ChatStreamEvent | None] = asyncio.Queue()
        run_state.subscribers.add(queue)
        try:
            for event in replay:
                yield event
            while not (run_state.done.is_set() and queue.empty()):
                event = await queue.get()
                if event is None:
                    break
                yield event
        finally:
            run_state.subscribers.discard(queue)

    async def _produce_run_events(
        self,
        *,
        run_state: _RunStreamState,
        agent: ChatAgent,
        message: str,
    ) -> None:
        """Drive agent streaming and broadcast normalized API events."""
        run_state.started.set()
        append = partial(self._append_event, run_state)
        guard = OutputGuard()
        final_state: Any | None = None
        outcome = "aborted"
        intent: str | None = None

        telemetry_token = start_run(run_state.run_id, run_state.thread_id)
        telemetry = current_run()
        assert telemetry is not None
        log_token = set_log_context(run_id=run_state.run_id, session_id=run_state.thread_id)

        async def fail(reason: str) -> None:
            run_state.failure_message = reason
            await append(
                "run.failed",
                {"code": "STREAM_EXECUTION_ERROR", "message": reason, "retryable": True},
            )

        await append(
            "run.started",
            {"message": "user request accepted", "resume_supported": True},
        )

        try:
            if run_state.cancel_requested:
                raise asyncio.CancelledError
            async with aclosing(
                self._agent_updates(
                    agent,
                    message,
                    run_state.streaming,
                    intent=run_state.preclassified_intent,
                )
            ) as updates:
                async for update in updates:
                    if run_state.cancel_requested:
                        raise asyncio.CancelledError
                    if update.kind == "final":
                        final_state = update.state
                    elif update.kind == "status":
                        stage = update.node or "workflow"
                        duration_ms = telemetry.record_stage(stage)
                        logger.info(
                            "Stage %s finished in %d ms",
                            stage,
                            duration_ms,
                            extra={"event": "stage", "stage": stage, "duration_ms": duration_ms},
                        )
                        chunks = update.payload.get("retrieved_chunks")
                        meta = {"chunk_count": len(chunks)} if isinstance(chunks, list) else {}
                        await append(
                            "run.status",
                            {
                                "stage": stage,
                                "label": _stage_label(update.node),
                                "meta": meta,
                            },
                        )

            if run_state.cancel_requested:
                raise asyncio.CancelledError
            if final_state is None:
                final_state = await self._invoke_agent(
                    agent,
                    message,
                    intent=run_state.preclassified_intent,
                )
            if run_state.cancel_requested:
                raise asyncio.CancelledError
            intent = getattr(final_state, "current_intent", None)
            if error := getattr(final_state, "error", None):
                outcome = "failed"
                run_state.status = "failed"
                await fail(safe_error_message(error))
            else:
                response_text = await guard.afilter_response(
                    _response_text(final_state),
                    session_id=run_state.thread_id,
                )
                citations = _citations(final_state)
                run_state.response = ChatResponse(
                    response=response_text,
                    thread_id=run_state.thread_id,
                    intent=intent,
                    documents_processed=0,
                    citations=citations,
                )
                if response_text:
                    telemetry.mark_first_token()
                    await append(
                        "message.delta", {"text": response_text, "index": len(response_text)}
                    )
                outcome = "completed"
                run_state.status = "completed"
                await append(
                    "run.completed",
                    {
                        "response": response_text,
                        "intent": intent,
                        "documents_processed": 0,
                        "citations": [
                            c.model_dump(mode="json") if hasattr(c, "model_dump") else c
                            for c in citations
                        ],
                    },
                )
        except asyncio.CancelledError:
            outcome = "cancelled"
            run_state.status = "cancelled"
            await append("run.cancelled", {"message": "Chat run stopped.", "response": ""})
            raise
        except Exception:
            # Details go to the logs, not to the client.
            outcome = "failed"
            run_state.status = "failed"
            logger.error("Streaming run failed", exc_info=True)
            await fail(CHAT_FAILURE_MESSAGE)
        finally:
            summary = telemetry.summary()
            logger.info(
                "Run %s finished as %s in %d ms",
                run_state.run_id,
                outcome,
                summary["total_ms"],
                extra={
                    "event": "run_summary",
                    "outcome": outcome,
                    "intent": intent,
                    "documents_processed": 0,
                    "citations": len(_citations(final_state)) if final_state is not None else 0,
                    **summary,
                },
            )
            reset_log_context(log_token)
            end_run(telemetry_token)
            run_state.done.set()
            for subscriber in list(run_state.subscribers):
                subscriber.put_nowait(None)
            self._session_manager.prune(self._running_threads())
            self._discard_evicted_runs()

    async def _invoke_agent(
        self,
        agent: ChatAgent,
        message: str,
        *,
        intent: str | None = None,
    ) -> Any:
        if intent is not None and isinstance(agent, PASsistantAgent):
            return await agent.chat_with_state(message, intent=intent)
        return await agent.chat_with_state(message)

    async def _agent_updates(
        self,
        agent: ChatAgent,
        message: str,
        streaming: bool,
        *,
        intent: str | None = None,
    ) -> AsyncGenerator[AgentStreamUpdate, None]:
        """Keep the existing agent entry point for each transport."""
        if streaming:
            stream = (
                agent.stream_chat(message, intent=intent)
                if intent is not None and isinstance(agent, PASsistantAgent)
                else agent.stream_chat(message)
            )
            try:
                async for update in stream:
                    yield update
            finally:
                close = getattr(stream, "aclose", None)
                if close is not None:
                    await close()
        else:
            state = await self._invoke_agent(agent, message, intent=intent)
            yield AgentStreamUpdate(kind="final", state=state)

    async def _append_event(
        self,
        run_state: _RunStreamState,
        event_type: str,
        data: dict[str, Any],
    ) -> None:
        """Store an event for replay and publish it to live subscribers."""
        run_state.sequence += 1
        event = ChatStreamEvent(
            event_id=f"{run_state.run_id}:{run_state.sequence}",
            event_type=event_type,  # type: ignore[arg-type]
            thread_id=run_state.thread_id,
            run_id=run_state.run_id,
            timestamp=datetime.now(UTC),
            sequence=run_state.sequence,
            data=data,
        )
        run_state.events.append(event)
        for subscriber in list(run_state.subscribers):
            await subscriber.put(event)


chat_service = ChatRouteService(session_manager=session_manager)


# --------------------------------------------------------------------------- #
# Document ingestion
# --------------------------------------------------------------------------- #
UPLOAD_FAILURE_MESSAGE = "Document ingestion failed."


async def _ingest_one(processor: DocumentProcessor, file: UploadFile) -> DocumentIngestionResponse:
    filename = file.filename or "upload"
    try:
        document = await processor.ingest_upload(await file.read(), filename)
    except Exception as exc:
        logger.error("Ingestion failed for %s: %s", filename, exc, exc_info=True)
        return DocumentIngestionResponse(
            success=False,
            document_id="error",
            filename=filename,
            document_type="other",
            status="failed",
            error=UPLOAD_FAILURE_MESSAGE,
        )
    finally:
        await file.close()
    return DocumentIngestionResponse(
        success=document.processing_status.value == "completed",
        document_id=document.document_id,
        filename=document.filename,
        document_type=document.document_type.value,
        status=document.processing_status.value,
        document_title=document.document_title,
        parsed_pages=document.parsed_pages,
        failed_pages=list(document.failed_pages or []),
        ocr_warnings=list(document.ocr_warnings or []),
        quality_warning=document.quality_warning,
        error=document.processing_error,
    )


async def handle_knowledge_base_ingestion(
    files: list[UploadFile],
) -> list[DocumentIngestionResponse]:
    """Ingest uploaded documents into the retrieval stack, one file at a time.

    A failing file is reported in its own response and doesn't stop the rest.
    """
    processor = create_document_processor()
    return [await _ingest_one(processor, file) for file in files]
