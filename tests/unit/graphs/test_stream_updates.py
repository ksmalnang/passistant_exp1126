"""Unit tests for the agent streaming update contract."""

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.agent import PASsistantAgent


class _StreamingGraph:
    async def astream(self, *args: Any, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        assert kwargs["stream_mode"] == "updates"
        yield {
            "generate_response": {
                "draft_response": "Halo dunia",
                "messages": [AIMessage(content="Halo dunia")],
            }
        }

    async def aget_state(self, config: Any) -> Any:
        return SimpleNamespace(
            values={
                "draft_response": "Halo dunia",
                "messages": [HumanMessage(content="apa itu KRS?"), AIMessage(content="Halo dunia")],
            }
        )


async def test_unit_stream_chat_emits_progress_and_final_state() -> None:
    agent = PASsistantAgent(
        app_factory=lambda checkpointer: _StreamingGraph(),
        checkpointer=InMemorySaver(),
    )

    updates = [update async for update in agent.stream_chat("apa itu KRS?")]

    assert [update.kind for update in updates] == ["status", "final"]
    assert updates[-1].state is not None
    assert [message.content for message in updates[-1].state.messages] == [
        "apa itu KRS?",
        "Halo dunia",
    ]
