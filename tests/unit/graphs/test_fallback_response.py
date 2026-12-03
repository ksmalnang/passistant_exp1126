"""Unit tests for the no-context fallback response node."""

from unittest.mock import Mock

from langchain_core.messages import AIMessage, HumanMessage

from src.graphs.workflow import WorkflowNodes, build_fallback_response, compile_app
from src.utils.nodes import ErrorHandlerNode
from src.utils.state import AgentState


def test_unit_04_fallback_message_survives_streamed_state_round_trip() -> None:
    """The fallback node emits a real message so streamed state re-validates."""
    state = AgentState(session_id="fallback-thread")
    state.messages.append(HumanMessage(content="A question with no indexed context"))

    # Mirrors Agent.stream_chat: dump the state, merge the node payload, re-validate.
    snapshot = state.model_dump()
    update = build_fallback_response(state)
    snapshot["messages"].extend(update["messages"])
    snapshot["draft_response"] = update["draft_response"]

    final_state = AgentState(**snapshot)

    assert isinstance(final_state.messages[-1], AIMessage)
    assert final_state.messages[-1].content == update["draft_response"]


def test_empty_retrieval_finishes_with_one_fallback_message() -> None:
    router = Mock()
    router.run.return_value = {"current_intent": "query_document"}
    retrieval = Mock()
    retrieval.run.return_value = {
        "retrieved_chunks": [],
        "retrieval_warning": "Acknowledge the gap and suggest uploading the specific document.",
    }
    response = Mock()
    response.run.return_value = {"draft_response": "Unexpected model answer"}
    graph = compile_app(
        nodes=WorkflowNodes(router, retrieval, response, ErrorHandlerNode()),
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="What is the policy?")]},
        config={"configurable": {"thread_id": "empty-results"}},
    )

    answers = [message.content for message in result["messages"] if isinstance(message, AIMessage)]
    assert answers == [result["draft_response"]]
    assert result["draft_response"].startswith("I couldn't find relevant information")
    assert "uploading" not in result["draft_response"]
    response.run.assert_not_called()
