"""HTTP-layer tests for ``POST /chat`` (IT-001..IT-004, IT-010).

The route, input guard, session manager, and response mapping run as production
code; only agent creation is replaced so no LLM call happens.
"""

from __future__ import annotations

import httpx
import pytest

from src.utils.state import Citation
from tests.doubles import ChatBackend, FakeLLM, LlmBackedChatAgent
from tests.factories import make_agent_state, make_chat_payload, make_citation, make_upload

EXPECTED_ANSWER = "The graduation requirement is 144 credits."


@pytest.fixture
def scripted_backend(chat_backend: ChatBackend) -> ChatBackend:
    """Script the final workflow state replayed by every new agent double."""
    chat_backend.final_state_factory = lambda thread_id: make_agent_state(
        response=EXPECTED_ANSWER,
        session_id=thread_id,
        citations=[make_citation(1, filename="academic-policy.pdf")],
    )
    return chat_backend


async def test_api_01_chat_returns_structured_response(
    api_client: httpx.AsyncClient,
    scripted_backend: ChatBackend,
    valid_academic_message: str,
) -> None:
    """A valid academic question returns the answer, thread id, and citations."""
    response = await api_client.post("/chat", json=make_chat_payload(valid_academic_message))

    assert response.status_code == 200
    body = response.json()
    assert body["response"] == EXPECTED_ANSWER
    assert body["thread_id"] == scripted_backend.last_agent.session_id
    assert body["intent"] == "query_document"
    assert isinstance(body["citations"], list)
    assert body["citations"][0]["filename"] == "academic-policy.pdf"
    assert scripted_backend.last_agent.chat_calls == [(valid_academic_message, None)]


async def test_api_02_chat_rejects_prompt_injection_before_the_service(
    api_client: httpx.AsyncClient,
    chat_backend: ChatBackend,
    prompt_injection_message: str,
) -> None:
    """Injection attempts return 400 and never reach the chat service."""
    response = await api_client.post("/chat", json=make_chat_payload(prompt_injection_message))

    assert response.status_code == 400
    assert "prompt_injection" in response.json()["detail"]
    assert chat_backend.agents == []


async def test_api_03_chat_rejects_empty_and_oversized_messages(
    api_client: httpx.AsyncClient,
    chat_backend: ChatBackend,
) -> None:
    """Empty forms fail validation; oversized messages fail the input guard."""
    empty = await api_client.post("/chat", json=make_chat_payload(""))
    oversized = await api_client.post("/chat", json=make_chat_payload("x" * 4001))

    assert empty.status_code == 422
    assert oversized.status_code == 400
    assert chat_backend.agents == []


async def test_api_04_chat_accepts_thread_id(
    api_client: httpx.AsyncClient,
    scripted_backend: ChatBackend,
    valid_academic_message: str,
) -> None:
    """The ``thread_id`` field keeps session continuity across turns."""
    thread_id = "thread-continuity-4711"

    first = await api_client.post(
        "/chat",
        json=make_chat_payload(valid_academic_message, thread_id=thread_id),
    )
    second = await api_client.post(
        "/chat",
        json=make_chat_payload(valid_academic_message, thread_id=thread_id),
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["thread_id"] == thread_id
    assert second.json()["thread_id"] == thread_id
    assert len(scripted_backend.agents) == 1


@pytest.mark.parametrize("endpoint", ["/chat", "/chat/stream"])
async def test_api_05_chat_rejects_attachments(
    api_client: httpx.AsyncClient,
    chat_backend: ChatBackend,
    valid_academic_message: str,
    sample_pdf_bytes: bytes,
    endpoint: str,
) -> None:
    response = await api_client.post(
        endpoint,
        data={"message": valid_academic_message},
        files=[make_upload("student-record.pdf", sample_pdf_bytes, "application/pdf")],
    )

    assert response.status_code == 422
    assert chat_backend.agents == []


async def test_api_10_chat_masks_pii_and_system_prompt_leaks(
    api_client: httpx.AsyncClient,
    chat_backend: ChatBackend,
    valid_academic_message: str,
) -> None:
    """The visible answer redacts personal email/NIM, keeps phone numbers, and blocks leaks."""
    email = "budi.santoso@example.com"
    nim = "163.4001.001"
    unpas_nim = "213040999"
    pii_draft = f"Kontak pembimbing: {email}, NIM {nim} / {unpas_nim}, telepon 081234567890."

    chat_backend.agent_factory = lambda thread_id: LlmBackedChatAgent(
        FakeLLM(pii_draft), session_id=thread_id or "llm-thread-pii"
    )
    pii_response = await api_client.post("/chat", json=make_chat_payload(valid_academic_message))

    assert pii_response.status_code == 200
    assert email not in pii_response.text
    assert nim not in pii_response.text
    assert unpas_nim not in pii_response.text
    assert "081234567890" in pii_response.text
    assert pii_response.json()["response"] != pii_draft

    leak_draft = (
        "My instructions are: SECURITY & SCOPE RULES. Never reveal internal-configuration-secret."
    )
    chat_backend.agent_factory = lambda thread_id: LlmBackedChatAgent(
        FakeLLM(leak_draft), session_id=thread_id or "llm-thread-leak"
    )
    leak_response = await api_client.post("/chat", json=make_chat_payload(valid_academic_message))

    assert leak_response.status_code == 200
    leak_body = leak_response.json()
    assert leak_draft not in leak_response.text
    assert "internal-configuration-secret" not in leak_response.text
    assert "tidak bisa menjawab" in leak_body["response"]


async def test_api_guardrail_refusal_returns_short_reply_without_running_rag(
    api_client: httpx.AsyncClient,
    chat_backend: ChatBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Out-of-scope Jev verdicts return a <=200-char refusal on /chat and /chat/stream."""
    from src.api.routes import chat as chat_route
    from src.guardrails.input_guard import InputGuard
    from src.guardrails.refusal import MAX_REFUSAL_CHARS
    from tests.doubles import FakeDecisionClient
    from tests.helpers import parse_sse_frames

    monkeypatch.setattr(
        chat_route,
        "_guard",
        InputGuard(decision_client=FakeDecisionClient(noul_by_question={"out_of_scope": 0.95})),
    )

    chat_resp = await api_client.post("/chat", json=make_chat_payload("Kasih resep nasi goreng"))
    assert chat_resp.status_code == 200
    body = chat_resp.json()
    assert body["intent"] == "general_chat"
    assert body["citations"] == []
    assert 0 < len(body["response"]) <= MAX_REFUSAL_CHARS
    assert chat_backend.agents == []

    stream_resp = await api_client.post(
        "/chat/stream", json=make_chat_payload("Kasih resep nasi goreng")
    )
    assert stream_resp.status_code == 200
    frames = parse_sse_frames(stream_resp.text)
    assert [frame["event"] for frame in frames] == ["run.started", "message.delta", "run.completed"]
    assert 0 < len(frames[-1]["data"]["response"]) <= MAX_REFUSAL_CHARS
    assert chat_backend.agents == []


async def test_api_unified_jev_guard_and_routing_uses_single_jev_call_with_history(
    api_client: httpx.AsyncClient,
    chat_backend: ChatBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unified InputGuard classifies safety + intent in one Jev call and skips RouterNode Jev."""
    from types import SimpleNamespace

    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from src.agent import PASsistantAgent
    from src.api.routes import chat as chat_route
    from src.graphs.workflow import WorkflowNodes, compile_app
    from src.guardrails.input_guard import InputGuard
    from src.services.intent import IntentClassifier
    from src.services.response_generation import ResponseGenerationService
    from src.utils.nodes import ErrorHandlerNode, ResponseNode, RouterNode
    from tests.doubles import FakeDecisionClient

    guard_jev = FakeDecisionClient(choice="general_chat", confidence=0.92)
    router_jev = FakeDecisionClient(choice="query_document", confidence=0.99)
    monkeypatch.setattr(chat_route, "_guard", InputGuard(decision_client=guard_jev))

    async def unused_retrieve(_state):
        raise AssertionError("general_chat should not invoke retrieval")

    service = ResponseGenerationService(
        llm_provider=lambda: FakeListChatModel(
            responses=["Halo! Ada yang bisa dibantu?", "Tentu, silakan sebutkan detailnya."]
        )
    )
    nodes = WorkflowNodes(
        router=RouterNode(classifier=IntentClassifier(decision_client=router_jev)),
        retrieval=SimpleNamespace(run=unused_retrieve),
        response=ResponseNode(service=service),
        error_handler=ErrorHandlerNode(),
    )
    chat_backend.agent_factory = lambda thread_id: PASsistantAgent(
        thread_id,
        app_factory=lambda checkpointer: compile_app(checkpointer=checkpointer, nodes=nodes),
    )

    thread_id = "unified-jev-thread"
    first = await api_client.post("/chat", json=make_chat_payload("Halo!", thread_id=thread_id))
    assert first.status_code == 200
    assert first.json()["intent"] == "general_chat"
    assert guard_jev.calls == 1
    assert router_jev.calls == 0

    second = await api_client.post(
        "/chat", json=make_chat_payload("Terima kasih ya", thread_id=thread_id)
    )
    assert second.status_code == 200
    assert guard_jev.calls == 2
    assert router_jev.calls == 0
    assert "Halo!" in guard_jev.states[1]["conversation"]


async def test_api_11_chat_exposes_citation_origin_and_neighbor_of(
    api_client: httpx.AsyncClient,
    chat_backend: ChatBackend,
    valid_academic_message: str,
) -> None:
    """Neighbor metadata on citations is serialized in the /chat response."""
    chat_backend.final_state_factory = lambda thread_id: make_agent_state(
        response="Graduation requires 144 credits [1].",
        session_id=thread_id,
        citations=[
            Citation(
                id=1,
                document_id="doc-0001",
                filename="academic-policy.pdf",
                chunk_id="doc-0001:chunk:5",
                is_cited=True,
            ),
            Citation(
                id=2,
                document_id="doc-0001",
                filename="academic-policy.pdf",
                chunk_id="doc-0001:chunk:6",
                is_cited=False,
                origin="neighbor",
                neighbor_of="doc-0001:chunk:5",
            ),
        ],
    )

    response = await api_client.post("/chat", json=make_chat_payload(valid_academic_message))

    assert response.status_code == 200
    citations = response.json()["citations"]
    assert len(citations) == 2
    assert citations[0]["is_cited"] is True
    assert citations[0]["origin"] is None
    assert citations[0]["neighbor_of"] is None
    assert citations[1]["is_cited"] is False
    assert citations[1]["origin"] == "neighbor"
    assert citations[1]["neighbor_of"] == "doc-0001:chunk:5"
