"""Error handling node."""

import logging

from langchain_core.messages import AIMessage

from src.utils.state import AgentState

logger = logging.getLogger(__name__)
CHAT_FAILURE_MESSAGE = "The chat run failed unexpectedly."
RETRIEVAL_FAILURE_MESSAGE = (
    "I'm having trouble accessing the document database. Please try again in a moment."
)


def safe_error_message(error: str) -> str:
    """Describe a chat failure without exposing upstream error details."""
    if error == RETRIEVAL_FAILURE_MESSAGE or error.startswith("Document retrieval failed:"):
        return RETRIEVAL_FAILURE_MESSAGE
    return CHAT_FAILURE_MESSAGE


class ErrorHandlerNode:
    """Handles errors and provides graceful fallbacks."""

    def run(self, state: AgentState) -> dict:
        """Handle any errors in state and provide recovery."""
        if not state.error:
            return {}

        logger.error("Handling error: %s", state.error)
        response = safe_error_message(state.error)
        return {
            "messages": [AIMessage(content=response)],
            "draft_response": response,
            "error": response,
            "retry_count": state.retry_count + 1,
        }
