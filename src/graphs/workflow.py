"""
LangGraph workflow definition for the academic services chatbot.

Defines the state graph with nodes and conditional edges,
compiling into a runnable LangGraph application.
"""

import logging
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.messages import AIMessage
from langgraph.graph import END, StateGraph

from src.graphs.checkpointing import create_checkpointer
from src.services.contracts import StateNode
from src.services.followup import JevFollowUpClassifier
from src.utils.nodes import (
    ErrorHandlerNode,
    ResponseNode,
    RetrievalNode,
    RouterNode,
)
from src.utils.state import AgentState

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkflowNodes:
    """Concrete workflow node set used to assemble the graph."""

    router: StateNode
    retrieval: StateNode
    response: StateNode
    error_handler: StateNode


# =============================================================================
# Conditional Edge Functions
# =============================================================================


def route_by_intent(
    state: AgentState,
) -> Literal["retrieve", "generate_response", "handle_error"]:
    """
    Route to appropriate node based on classified intent.

    Returns:
        Next node name
    """
    if state.error:
        return "handle_error"
    if state.current_intent == "query_document" or state.requires_retrieval:
        return "retrieve"
    return "generate_response"


def check_retrieval_results(
    state: AgentState,
) -> Literal["generate_response", "fallback_response", "handle_error"]:
    """
    Check if retrieval produced results.

    Returns:
        Next node name
    """
    if state.error:
        return "handle_error"
    if state.retrieved_chunks:
        return "generate_response"
    return "fallback_response"


def check_errors(state: AgentState) -> str:
    """
    Check if there are errors that need handling.

    Returns:
        Next node name or END
    """
    if state.error:
        return "handle_error"
    return END


def build_fallback_response(state: AgentState) -> dict:
    """Return an honest fallback when retrieval produced no usable context."""
    content = (
        "I couldn't find relevant information in the indexed academic documents. "
        "Try rephrasing the question or contact the academic office for confirmation."
    )
    return {
        "messages": [AIMessage(content=content)],
        "draft_response": content,
        "turn_count": state.turn_count + 1,
    }


# =============================================================================
# Workflow Creation
# =============================================================================


def create_default_nodes() -> WorkflowNodes:
    """Create the default workflow node instances."""
    return WorkflowNodes(
        router=RouterNode(),
        retrieval=RetrievalNode(follow_up_classifier=JevFollowUpClassifier()),
        response=ResponseNode(),
        error_handler=ErrorHandlerNode(),
    )


def create_workflow(nodes: WorkflowNodes | None = None) -> StateGraph:
    # Initialize workflow with state schema
    workflow = StateGraph(AgentState)

    # --- Initialize node instances ---
    resolved_nodes = nodes or create_default_nodes()

    # ====================================================================
    # Add Nodes
    # ====================================================================

    workflow.add_node("router_node", resolved_nodes.router.run)
    workflow.add_node("retrieve", resolved_nodes.retrieval.run)
    workflow.add_node("generate_response", resolved_nodes.response.run)
    workflow.add_node("handle_error", resolved_nodes.error_handler.run)

    # Fallback response when no retrieval results
    workflow.add_node("fallback_response", build_fallback_response)

    # ====================================================================
    # Define Edges
    # ====================================================================

    # Entry point
    workflow.set_entry_point("router_node")

    # Router conditional edges
    workflow.add_conditional_edges(
        "router_node",
        route_by_intent,
        {
            "retrieve": "retrieve",
            "generate_response": "generate_response",
            "handle_error": "handle_error",
        },
    )

    # Retrieval -> check results or response
    workflow.add_conditional_edges(
        "retrieve",
        check_retrieval_results,
        {
            "generate_response": "generate_response",
            "fallback_response": "fallback_response",
            "handle_error": "handle_error",
        },
    )

    workflow.add_edge("fallback_response", END)

    # Response -> error check
    workflow.add_conditional_edges(
        "generate_response",
        check_errors,
        {
            "handle_error": "handle_error",
            END: END,
        },
    )

    # Error handler -> end (prevent infinite loops)
    workflow.add_edge("handle_error", END)

    logger.info("Workflow graph created with %d nodes", len(workflow.nodes))
    return workflow


def compile_app(checkpointer=None, nodes: WorkflowNodes | None = None):
    """
    Compile the workflow into a runnable LangGraph application.

    Args:
        checkpointer: Optional checkpointer for persistence

    Returns:
        Compiled application ready for invocation
    """
    workflow = create_workflow(nodes=nodes)

    if checkpointer is None:
        # Use in-memory checkpointer for development
        checkpointer = create_checkpointer()

    app = workflow.compile(checkpointer=checkpointer)

    logger.info("Application compiled with checkpointer: %s", type(checkpointer).__name__)
    return app


_default_app: Any | None = None


def get_compiled_app() -> Any:
    """Return the process-wide compiled application."""
    global _default_app
    if _default_app is None:
        _default_app = compile_app()
    return _default_app
