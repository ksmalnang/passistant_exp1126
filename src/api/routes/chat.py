"""Text-only chat endpoints with an optional thread identifier."""

from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    Depends,
    Header,
    HTTPException,
    Query,
    status,
)
from fastapi.responses import StreamingResponse

from src.api.helpers import enforce_rate_limit
from src.api.models import (
    ChatCancelResponse,
    ChatInput,
    ChatResponse,
    ChatStreamInput,
    ErrorResponse,
)
from src.api.services import (
    ChatRunCancelledError,
    ChatRunConflictError,
    ChatRunFailedError,
    ChatRunMismatchError,
    ChatRunNotFoundError,
    chat_service,
)
from src.guardrails.input_guard import InputGuard, InputGuardResult

_guard = InputGuard()

ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse, "description": "The request payload is invalid."},
    429: {"model": ErrorResponse, "description": "Rate limit exceeded."},
}

router = APIRouter(tags=["Chat"])


async def _validate_message(message: str, *, thread_id: str | None = None) -> InputGuardResult:
    history = await chat_service.get_recent_history(thread_id)
    result = await _guard.avalidate(message, history=history, session_id=thread_id)
    if result.action == "reject":
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Message rejected: {result.reason}")
    return result


def _sse(events: AsyncIterator[Any]) -> StreamingResponse:
    async def encoded() -> AsyncIterator[str]:
        async for event in events:
            yield chat_service.encode_sse_event(event)

    return StreamingResponse(
        encoded(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/chat",
    summary="Send a chat message",
    dependencies=[Depends(enforce_rate_limit)],
    responses={
        **ERROR_RESPONSES,
        409: {
            "model": ErrorResponse,
            "description": "The chat run was cancelled or another run is already in progress.",
        },
        500: {"model": ErrorResponse, "description": "The chat run failed."},
    },
)
async def chat(data: ChatInput) -> ChatResponse:
    """Chat with the agent using text."""
    guard_result = await _validate_message(data.message, thread_id=data.thread_id)
    sanitized = guard_result.sanitized or data.message.strip()
    if guard_result.action == "refuse":
        return await chat_service.handle_guardrail_refusal(
            reason=guard_result.reason or "out_of_scope",
            message=sanitized,
            thread_id=data.thread_id,
        )
    try:
        return await chat_service.handle_chat_message(
            message=sanitized,
            thread_id=data.thread_id,
            intent=guard_result.intent,
        )
    except (ChatRunCancelledError, ChatRunConflictError) as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except ChatRunFailedError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, str(exc)) from exc


@router.post(
    "/chat/stream",
    summary="Stream a chat message",
    dependencies=[Depends(enforce_rate_limit)],
    responses=ERROR_RESPONSES,
)
async def chat_stream(
    data: ChatStreamInput,
    last_event_id_header: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    last_event_id_query: Annotated[str | None, Query(alias="last_event_id")] = None,
) -> StreamingResponse:
    """Same as `/chat`, but replies with SSE events."""
    last_event_id = (
        last_event_id_header if last_event_id_header is not None else last_event_id_query
    )
    preclassified_intent: str | None = None
    if last_event_id is None:
        if not data.message:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "Field 'message' is required when starting a new stream.",
            )
        guard_result = await _validate_message(data.message, thread_id=data.thread_id)
        message = guard_result.sanitized or data.message.strip()
        if guard_result.action == "refuse":
            return _sse(
                chat_service.stream_guardrail_refusal(
                    reason=guard_result.reason or "out_of_scope",
                    message=message,
                    thread_id=data.thread_id,
                )
            )
        preclassified_intent = guard_result.intent
    else:
        message = (data.message or "").strip()

    events = chat_service.stream_chat_message(
        message=message,
        thread_id=data.thread_id,
        last_event_id=last_event_id,
        intent=preclassified_intent,
    )
    return _sse(events)


@router.post(
    "/chat/{thread_id}/cancel",
    summary="Stop the current chat run",
    responses={
        404: {"model": ErrorResponse, "description": "No retained run for this thread."},
        409: {"model": ErrorResponse, "description": "The run_id targets a different run."},
    },
)
async def cancel_chat(thread_id: str, run_id: str | None = None) -> ChatCancelResponse:
    """Stop HTTP, SSE, or WebSocket generation; optionally guard against stale run IDs."""
    try:
        return await chat_service.cancel_run(thread_id, run_id)
    except ChatRunNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except ChatRunMismatchError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
