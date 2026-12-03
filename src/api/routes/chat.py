"""Text-only chat endpoints with an optional thread identifier."""

from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    Depends,
    Form,
    HTTPException,
    Request,
    status,
)
from fastapi.responses import StreamingResponse

from src.api.models import ChatCancelResponse, ChatInput, ChatResponse, ErrorResponse
from src.api.services import (
    ChatRunCancelledError,
    ChatRunFailedError,
    ChatRunMismatchError,
    ChatRunNotFoundError,
    chat_service,
)
from src.guardrails.input_guard import InputGuard

_guard = InputGuard()

ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse, "description": "The request payload is invalid."},
    429: {"model": ErrorResponse, "description": "Rate limit exceeded."},
}


def _enforce_rate_limit(request: Request) -> None:
    client = request.client.host if request.client else "unknown"
    if not request.app.state.rate_limiter.allow(client):
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Rate limit exceeded. Please try again later.",
        )


router = APIRouter()


async def _chat_input(
    data: Annotated[ChatInput, Form()],
) -> ChatInput:
    """Parse the form and run the input guard once, for every chat route."""
    result = _guard.validate(data.message)
    if not result.safe:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Message rejected: {result.reason}")
    return ChatInput(
        message=result.sanitized or data.message.strip(),
        thread_id=data.thread_id,
    )


ChatInputDep = Annotated[ChatInput, Depends(_chat_input)]


def _sse(events: AsyncIterator[Any]) -> StreamingResponse:
    async def encoded() -> AsyncIterator[str]:
        async for event in events:
            yield chat_service.encode_sse_event(event)

    return StreamingResponse(encoded(), media_type="text/event-stream")


@router.post(
    "/chat",
    summary="Send a chat message",
    dependencies=[Depends(_enforce_rate_limit)],
    responses={
        **ERROR_RESPONSES,
        409: {"model": ErrorResponse, "description": "The chat run was cancelled."},
        500: {"model": ErrorResponse, "description": "The chat run failed."},
    },
)
async def chat(data: ChatInputDep) -> ChatResponse:
    """Chat with the agent using text."""
    try:
        return await chat_service.handle_chat_message(
            message=data.message, thread_id=data.thread_id
        )
    except ChatRunCancelledError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except ChatRunFailedError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, str(exc)) from exc


@router.post(
    "/chat/stream",
    summary="Stream a chat message",
    dependencies=[Depends(_enforce_rate_limit)],
    responses=ERROR_RESPONSES,
)
async def chat_stream(data: ChatInputDep, request: Request) -> StreamingResponse:
    """Same as `/chat`, but replies with SSE events."""
    last_event_id = request.headers.get("Last-Event-ID")
    if last_event_id is None:
        last_event_id = request.query_params.get("last_event_id")
    events = chat_service.stream_chat_message(
        message=data.message,
        thread_id=data.thread_id,
        last_event_id=last_event_id,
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
