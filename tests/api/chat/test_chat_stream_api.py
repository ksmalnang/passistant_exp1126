"""HTTP-layer tests for ``POST /chat/stream`` (IT-009).

The SSE framing, replay buffer, and event sequencing run as production code; the
agent double decides what the run emits.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.agent import PASsistantAgent
from src.graphs.workflow import WorkflowNodes, compile_app
from src.services.contracts import AgentStreamUpdate
from src.services.intent import IntentClassifier
from src.services.response_generation import GroundedAnswerEditor, ResponseGenerationService
from src.utils.nodes import ErrorHandlerNode, ResponseNode, RetrievalNode, RouterNode
from tests.doubles import ChatBackend, RecordingChatAgent
from tests.factories import make_agent_state, make_chat_payload
from tests.helpers import parse_sse_frames

STREAM_ANSWER = "Syarat kelulusan mencakup 144 SKS dengan IPK minimal 2.75."


class _FailingStreamAgent(RecordingChatAgent):
    """Agent double whose stream aborts after the first status update."""

    async def stream_chat(
        self,
        message: str,
        files: list[tuple[str, bytes]] | None = None,
    ) -> AsyncIterator[AgentStreamUpdate]:
        """Emit one status update and then fail, as an upstream outage would."""
        del message, files
        yield AgentStreamUpdate(kind="status", node="retrieval", payload={})
        raise RuntimeError("upstream streaming failure")


@pytest.fixture
def scripted_backend(chat_backend: ChatBackend) -> ChatBackend:
    """Script the final workflow state used by the streaming agent double."""
    chat_backend.final_state_factory = lambda thread_id: make_agent_state(
        response=STREAM_ANSWER,
        session_id=thread_id,
    )
    return chat_backend


async def test_api_09_chat_stream_emits_ordered_sse_events(
    api_client: httpx.AsyncClient,
    scripted_backend: ChatBackend,
    valid_academic_message: str,
) -> None:
    """Streaming emits ordered run/delta events, then a single terminal event."""
    response = await api_client.post(
        "/chat/stream",
        data=make_chat_payload(valid_academic_message),
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"

    frames = parse_sse_frames(response.text)
    events = [frame["event"] for frame in frames]
    assert events[0] == "run.started"
    assert events[-1] == "run.completed"
    assert "message.delta" in events
    assert "run.failed" not in events
    assert all(frame["id"] for frame in frames)

    sequences = [frame["payload"]["sequence"] for frame in frames]
    assert sequences == sorted(sequences)
    assert len(set(sequences)) == len(sequences)

    streamed_text = "".join(
        frame["data"]["text"] for frame in frames if frame["event"] == "message.delta"
    )
    assert streamed_text == STREAM_ANSWER
    assert frames[-1]["data"]["response"] == STREAM_ANSWER
    assert {frame["payload"]["thread_id"] for frame in frames} == {
        scripted_backend.last_agent.session_id
    }

    scripted_backend.agent_factory = lambda thread_id: _FailingStreamAgent(
        session_id=thread_id or "failing-stream-thread"
    )
    failed_response = await api_client.post(
        "/chat/stream",
        data=make_chat_payload(valid_academic_message),
    )

    assert failed_response.status_code == 200
    failed_frames = parse_sse_frames(failed_response.text)
    failed_events = [frame["event"] for frame in failed_frames]
    assert failed_events[-1] == "run.failed"
    assert "run.completed" not in failed_events
    assert failed_frames[-1]["data"]["message"] == "The chat run failed unexpectedly."


MASKED_STREAM_ANSWER = "NIM mahasiswa adalah [NIM disamarkan] dan proses selesai."


class _PiiStreamAgent(RecordingChatAgent):
    """Agent double that streams an answer carrying a full student NIM."""

    async def stream_chat(
        self,
        message: str,
        files: list[tuple[str, bytes]] | None = None,
    ) -> AsyncIterator[AgentStreamUpdate]:
        """Emit the NIM in two token chunks so it arrives split."""
        del message, files
        yield AgentStreamUpdate(kind="token", text="NIM mahasiswa adalah 123.")
        yield AgentStreamUpdate(kind="token", text="4567.890 dan proses selesai.")
        yield AgentStreamUpdate(
            kind="final",
            state=make_agent_state(
                response=MASKED_STREAM_ANSWER,
                session_id=self.session_id,
            ),
        )


async def test_api_10_streamed_tokens_are_masked_before_reaching_the_client(
    api_client: httpx.AsyncClient,
    chat_backend: ChatBackend,
    valid_academic_message: str,
) -> None:
    """Guarded deltas never publish a partial or complete NIM."""
    chat_backend.agent_factory = lambda thread_id: _PiiStreamAgent(
        session_id=thread_id or "pii-stream-thread"
    )

    response = await api_client.post(
        "/chat/stream",
        data=make_chat_payload(valid_academic_message),
    )

    frames = parse_sse_frames(response.text)
    streamed_text = "".join(
        frame["data"]["text"] for frame in frames if frame["event"] == "message.delta"
    )

    assert "123.4567.890" not in streamed_text
    assert streamed_text == MASKED_STREAM_ANSWER
    assert frames[-1]["event"] == "run.completed"
    assert frames[-1]["data"]["response"] == MASKED_STREAM_ANSWER


async def test_stream_status_excludes_internal_workflow_payload(
    api_client, chat_backend, valid_academic_message
) -> None:
    agent = RecordingChatAgent()
    agent.stream_script = [
        AgentStreamUpdate(
            kind="status",
            node="retrieve",
            payload={
                "retrieved_chunks": [{"text": "fixture source excerpt"}],
                "resolved_query": "fixture rewritten question",
                "graph_trace": {"entities": ["fixture internal entity"]},
            },
        ),
        AgentStreamUpdate(kind="final", state=make_agent_state()),
    ]
    chat_backend.agent_factory = lambda _: agent

    response = await api_client.post("/chat/stream", data={"message": valid_academic_message})

    frames = parse_sse_frames(response.text)
    assert next(frame["data"]["meta"] for frame in frames if frame["event"] == "run.status") == {
        "chunk_count": 1
    }
    assert "fixture source excerpt" not in response.text
    assert "fixture rewritten question" not in response.text
    assert "fixture internal entity" not in response.text


@pytest.mark.parametrize("path", ["/chat/stream", "/chat"])
async def test_chat_publishes_only_the_edited_answer_and_safe_citation(
    api_client, chat_backend, valid_academic_message, path
) -> None:
    async def route(state):
        return {"current_intent": "query_document"}

    async def retrieve(state):
        return {
            "retrieved_chunks": [
                {
                    "chunk_id": "doc:chunk:0",
                    "document_id": "doc",
                    "filename": "rules.pdf",
                    "score": 0.9,
                    "text": "Syaratnya 144 SKS. Kontak: reader@example.invalid.",
                }
            ]
        }

    service = ResponseGenerationService(
        llm_provider=lambda: FakeListChatModel(responses=["Syaratnya 120 SKS [1]."]),
        grounding_editor=GroundedAnswerEditor(
            llm_provider=lambda: FakeListChatModel(responses=["Syaratnya 144 SKS [1]."])
        ),
    )
    nodes = WorkflowNodes(
        SimpleNamespace(run=route),
        SimpleNamespace(run=retrieve),
        ResponseNode(service=service),
        ErrorHandlerNode(),
    )
    chat_backend.agent_factory = lambda thread_id: PASsistantAgent(
        thread_id, app_factory=lambda checkpointer: compile_app(checkpointer, nodes)
    )

    response = await api_client.post(path, data={"message": valid_academic_message})

    assert response.status_code == 200
    answer = "Syaratnya 144 SKS [1]."
    if path == "/chat/stream":
        frames = parse_sse_frames(response.text)
        deltas = "".join(
            frame["data"]["text"] for frame in frames if frame["event"] == "message.delta"
        )
        assert deltas == answer
        result = frames[-1]["data"]
    else:
        result = response.json()
    assert result["response"] == answer
    assert "reader@example.invalid" not in response.text
    assert "[email disamarkan]" in result["citations"][0]["snippet"]


async def test_stale_cursor_does_not_replay_a_different_run(
    api_client, scripted_backend, valid_academic_message
) -> None:
    request = make_chat_payload(valid_academic_message, thread_id="resume-thread")
    first = parse_sse_frames((await api_client.post("/chat/stream", data=request)).text)
    second = parse_sse_frames((await api_client.post("/chat/stream", data=request)).text)

    response = await api_client.post(
        "/chat/stream", data=request, headers={"Last-Event-ID": first[0]["id"]}
    )

    assert first[0]["payload"]["run_id"] != second[0]["payload"]["run_id"]
    frames = parse_sse_frames(response.text)
    assert [frame["event"] for frame in frames] == ["run.failed"]
    assert frames[0]["data"]["code"] == "RESUME_UNAVAILABLE"
    assert len(scripted_backend.last_agent.stream_calls) == 2


@pytest.mark.parametrize("cursor", ["", "1", "expired-run:1"])
async def test_invalid_cursor_does_not_start_chat(
    api_client, chat_backend, valid_academic_message, cursor
) -> None:
    response = await api_client.post(
        "/chat/stream",
        data=make_chat_payload(valid_academic_message, thread_id="unknown-thread"),
        headers={"Last-Event-ID": cursor},
    )

    frames = parse_sse_frames(response.text)
    assert [frame["event"] for frame in frames] == ["run.failed"]
    assert frames[0]["data"]["code"] == "RESUME_UNAVAILABLE"
    assert not chat_backend.agents


@pytest.mark.parametrize("path", ["/chat/stream", "/chat"])
async def test_retrieval_failure_returns_a_safe_error(
    api_client, chat_backend, valid_academic_message, path
) -> None:
    backend = Mock(search_many=AsyncMock(side_effect=OSError("private Qdrant connection detail")))
    response_node = Mock()
    response_node.run.return_value = {"draft_response": "Unexpected model answer"}
    nodes = WorkflowNodes(
        router=RouterNode(classifier=IntentClassifier(llm_provider=lambda: None)),
        retrieval=RetrievalNode(retriever=backend, llm_provider=lambda: None),
        response=response_node,
        error_handler=ErrorHandlerNode(),
    )
    chat_backend.agent_factory = lambda thread: PASsistantAgent(
        session_id=thread,
        app_factory=lambda checkpointer: compile_app(checkpointer=checkpointer, nodes=nodes),
    )

    response = await api_client.post(path, data={"message": valid_academic_message})

    assert "private Qdrant connection detail" not in response.text
    if path == "/chat/stream":
        frames = parse_sse_frames(response.text)
        assert frames[-1]["event"] == "run.failed"
        assert "document database" in frames[-1]["data"]["message"]
        assert all(frame["event"] != "message.delta" for frame in frames)
    else:
        assert response.status_code == 500
        assert "document database" in response.json()["detail"]
    response_node.run.assert_not_called()


async def test_stream_resume_allows_omitting_message_while_new_stream_requires_it(
    api_client: httpx.AsyncClient,
    scripted_backend: ChatBackend,
    valid_academic_message: str,
) -> None:
    missing_message = await api_client.post("/chat/stream", data={"thread_id": "resume-no-msg"})
    assert missing_message.status_code == 422

    first = await api_client.post(
        "/chat/stream",
        data=make_chat_payload(valid_academic_message, thread_id="resume-no-msg"),
    )
    first_frames = parse_sse_frames(first.text)
    cursor = first_frames[0]["id"]

    resumed = await api_client.post(
        "/chat/stream",
        data={"thread_id": "resume-no-msg"},
        headers={"Last-Event-ID": cursor},
    )
    assert resumed.status_code == 200
    resumed_frames = parse_sse_frames(resumed.text)
    assert resumed_frames[-1]["event"] == "run.completed"
    assert resumed_frames[-1]["payload"]["run_id"] == first_frames[0]["payload"]["run_id"]
    assert len(scripted_backend.last_agent.stream_calls) == 1


async def test_concurrent_different_message_on_same_thread_conflicts(
    api_client: httpx.AsyncClient,
    chat_backend: ChatBackend,
) -> None:
    import asyncio

    from tests.doubles import StoppableChatAgent

    thread_id = "busy-thread"
    agent = StoppableChatAgent(thread_id)
    chat_backend.agent_factory = lambda _: agent

    first = asyncio.create_task(
        api_client.post(
            "/chat/stream",
            data=make_chat_payload("Pertanyaan pertama?", thread_id=thread_id),
        )
    )
    try:
        await asyncio.wait_for(agent.started.wait(), timeout=5)

        conflict_chat = await api_client.post(
            "/chat",
            data=make_chat_payload("Pertanyaan berbeda?", thread_id=thread_id),
        )
        assert conflict_chat.status_code == 409

        conflict_stream = await api_client.post(
            "/chat/stream",
            data=make_chat_payload("Pertanyaan berbeda lagi?", thread_id=thread_id),
        )
        frames = parse_sse_frames(conflict_stream.text)
        assert [frame["event"] for frame in frames] == ["run.failed"]
        assert frames[0]["data"]["code"] == "RUN_IN_PROGRESS"
        assert frames[0]["data"]["retryable"] is True
    finally:
        agent.release.set()
        await asyncio.wait_for(first, timeout=5)
