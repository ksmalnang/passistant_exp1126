"""Unit tests for intent-based workflow routing."""

from src.graphs.workflow import route_by_intent
from src.utils.state import AgentState


def test_general_chat_routes_to_response() -> None:
    assert route_by_intent(AgentState(current_intent="general_chat")) == "generate_response"


def test_document_question_without_files_retrieves() -> None:
    """A document question with no attachment keeps its retrieval route."""
    assert route_by_intent(AgentState(current_intent="query_document")) == "retrieve"
