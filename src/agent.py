"""
Academic Services Chatbot - Main Agent Entry Point

This module provides the primary interface for running the LangGraph agent.
It handles configuration, compilation, and execution of the chatbot workflow.

Usage:
    # Programmatic usage
    from src.agent import PASsistantAgent

    agent = PASsistantAgent()
    result = await agent.chat("Apa syarat kelulusan?")

    # LangGraph deployment (langgraph.json entry point)
    from src.agent import compiled_app
    # The `compiled_app` is the compiled LangGraph application for deployment
"""

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any, Optional

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.config import configure_logging, get_settings
from src.graphs.checkpointing import create_checkpointer
from src.graphs.workflow import compile_app, get_compiled_app
from src.guardrails.input_guard import InputGuard
from src.guardrails.refusal import generate_refusal
from src.services.contracts import AgentStreamUpdate
from src.telemetry import current_run
from src.utils.messages import conversation_transcript, message_text
from src.utils.nodes.error_handler import safe_error_message
from src.utils.state import AgentState

configure_logging()
logger = logging.getLogger(__name__)


class PASsistantAgent:
    """Session-backed text chat for academic services and indexed documents."""

    def __init__(
        self,
        session_id: Optional[str] = None,
        app_factory: Callable[..., Any] | None = None,
        checkpointer: InMemorySaver | None = None,
    ):
        """
        Initialize the agent.

        Args:
            session_id: Optional session identifier for persistence
            app_factory: Optional graph factory; the process-wide app is reused by default
            checkpointer: Optional checkpointer; forces a dedicated compiled app
        """
        self.settings = get_settings()
        self.session_id = session_id or str(uuid.uuid4())

        if app_factory is None and checkpointer is None:
            self.app = get_compiled_app()
        else:
            graph_factory: Callable[..., Any] = app_factory or compile_app
            self.checkpointer = checkpointer or create_checkpointer()
            self.app = graph_factory(checkpointer=self.checkpointer)

        logger.info("Agent initialized with session: %s", self.session_id)

    @property
    def thread_id(self) -> str:
        """Public thread identifier alias for the existing session id."""
        return self.session_id

    async def chat(
        self,
        message: str,
        *,
        intent: str | None = None,
    ) -> str:
        """
        Send a text message to the agent.

        Args:
            message: User message text
            intent: Optional intent pre-classified by the unified input guard

        Returns:
            Agent response text
        """
        final_state = await self.chat_with_state(message, intent=intent)
        return self._extract_response_text(final_state)

    async def chat_with_state(
        self,
        message: str,
        *,
        intent: str | None = None,
    ) -> AgentState:
        """
        Run one chat turn and return the final workflow state.

        Args:
            message: User message text
            intent: Optional intent pre-classified by the unified input guard

        Returns:
            Final agent state after graph execution
        """
        state = self._build_initial_state(message, preclassified_intent=intent)
        config = self._build_run_config()

        try:
            result = await self.app.ainvoke(
                state.model_dump(),
                config=config,
            )
            return AgentState(**result)

        except Exception as exc:
            logger.error("Agent execution failed: %s", exc, exc_info=True)
            message = safe_error_message(str(exc))
            return AgentState(
                session_id=self.session_id,
                messages=state.messages,
                error=message,
                draft_response=message,
            )

    async def stream_chat(
        self,
        message: str,
        *,
        intent: str | None = None,
    ) -> AsyncIterator[AgentStreamUpdate]:
        """
        Stream agent responses for real-time updates.

        Yields intermediate state updates during graph execution.

        Args:
            message: User message text
            intent: Optional intent pre-classified by the unified input guard

        Yields:
            Structured status and final-state updates
        """
        state = self._build_initial_state(message, preclassified_intent=intent)
        config = self._build_run_config()
        state_snapshot = state.model_dump()

        try:
            async for payload in self.app.astream(
                state.model_dump(),
                config=config,
                stream_mode="updates",
            ):
                if not isinstance(payload, dict):
                    continue

                for node_name, node_update in payload.items():
                    if not isinstance(node_update, dict):
                        continue
                    self._merge_state_snapshot(state_snapshot, node_update)
                    yield AgentStreamUpdate(
                        kind="status",
                        node=node_name,
                        payload=node_update,
                        state=AgentState(**state_snapshot),
                    )

            final_state = await self._resolve_stream_final_state(config, state_snapshot)
            yield AgentStreamUpdate(kind="final", state=final_state)
        except Exception as exc:
            logger.error("Agent streaming failed: %s", exc, exc_info=True)
            message = safe_error_message(str(exc))
            self._merge_state_snapshot(
                state_snapshot,
                {
                    "error": message,
                    "draft_response": message,
                },
            )
            yield AgentStreamUpdate(kind="final", state=AgentState(**state_snapshot))

    async def aget_history(self, limit: int = 6) -> str | None:
        """Return recent conversation transcript from the checkpointer, if available."""
        get_state: object = getattr(self.app, "aget_state", None)
        if not callable(get_state):
            return None
        try:
            state_obj = await get_state(self._build_run_config())  # type: ignore[reportGeneralTypeIssues]
        except Exception:
            return None
        values = getattr(state_obj, "values", None)
        messages = values.get("messages") if isinstance(values, dict) else None
        if not messages:
            return None
        return conversation_transcript(messages, limit=limit) or None

    def _build_initial_state(
        self,
        message: str,
        *,
        preclassified_intent: str | None = None,
    ) -> AgentState:
        """Build the initial graph state for a chat turn."""
        state = AgentState(
            session_id=self.session_id,
            preclassified_intent=preclassified_intent,
        )
        state.messages.append(HumanMessage(content=message))
        return state

    def _build_run_config(self) -> dict[str, Any]:
        """Build the runtime configuration for LangGraph execution."""
        config: dict[str, Any] = {
            "configurable": {"thread_id": self.session_id},
            "recursion_limit": 25,
        }
        run = current_run()
        if run is not None:
            if run.usage_callback is None:
                run.usage_callback = UsageMetadataCallbackHandler()
            config["callbacks"] = [run.usage_callback]
        return config

    async def _resolve_stream_final_state(
        self,
        config: dict[str, Any],
        state_snapshot: dict[str, Any],
    ) -> AgentState:
        """Resolve the final graph state from the streamed run when possible."""
        get_state: object = getattr(self.app, "aget_state", None)
        if callable(get_state):
            try:
                state_obj = await get_state(config)  # type: ignore[reportGeneralTypeIssues]
                values = getattr(state_obj, "values", None)
                if isinstance(values, dict):
                    state_snapshot.update(values)
            except Exception:
                logger.debug("Compiled graph does not expose aget_state() for streamed runs.")
        return AgentState(**state_snapshot)

    def _merge_state_snapshot(self, snapshot: dict[str, Any], update: dict[str, Any]) -> None:
        """Merge a partial LangGraph state update into the current snapshot."""
        for key, value in update.items():
            if key == "messages" and isinstance(value, list):
                snapshot.setdefault("messages", [])
                snapshot["messages"].extend(value)
                continue
            if key in {"citations", "retrieved_chunks"}:
                snapshot[key] = list(value) if isinstance(value, list) else value
                continue
            snapshot[key] = value

    def _extract_response_text(self, final_state: AgentState) -> str:
        """Resolve the assistant response from the final graph state."""
        if final_state.draft_response:
            return str(final_state.draft_response)
        if final_state.messages:
            for message in reversed(final_state.messages):
                if isinstance(message, AIMessage):
                    return message_text(message.content)
            last_message = final_state.messages[-1]
            return message_text(last_message.content)
        return "I processed your request but have no response to provide."


# =============================================================================
# LangGraph Deployment Entry Point
# =============================================================================

# Process-wide compiled application; imported by langgraph.json as the entry point
compiled_app = get_compiled_app()


# =============================================================================
# CLI / Direct Execution
# =============================================================================


def main() -> None:
    """Run the interactive console entry point."""
    asyncio.run(_chat_loop())


async def _chat_loop() -> None:
    """Interactive CLI for testing the agent."""
    print("=" * 60)
    print("Academic Services Chatbot")
    print("Type 'quit' to exit")
    print("=" * 60)

    agent = PASsistantAgent()
    guard = InputGuard()

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if user_input.lower() in ["quit", "exit", "q"]:
                print("Goodbye!")
                break

            history = await agent.aget_history()
            verdict = await guard.avalidate(
                user_input,
                history=history,
                session_id=agent.session_id,
            )
            if verdict.action == "reject":
                print(f"\nAssistant: Permintaan ditolak ({verdict.reason}).")
                continue
            if verdict.action == "refuse":
                refusal = await generate_refusal(
                    verdict.reason or "out_of_scope",
                    verdict.sanitized or user_input,
                )
                print(f"\nAssistant: {refusal}")
                continue

            response = await agent.chat(
                verdict.sanitized or user_input,
                intent=verdict.intent,
            )
            print(f"\nAssistant: {response}")

        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
