"""Opt-in end-to-end tests across the real workflow, retrieval, and providers.

Enable with ``PASSISTANT_SYSTEM_TESTS=1`` in an environment that has live
Qdrant, embeddings, and LLM credentials (plus ``ZHIPU_API_KEY`` for the
document-ingestion scenarios). Without the flag every test skips.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import httpx
import pytest
from langchain_core.messages import AIMessageChunk

from src.utils.tools import VectorStoreTools
from tests.factories import (
    build_pdf_bytes,
    make_chat_payload,
    make_upload,
)
from tests.helpers import parse_sse_frames
from tests.system.conftest import KnowledgeBase

pytestmark = pytest.mark.system

ACADEMIC_FALLBACK_MARKERS = ("couldn't find", "could not find", "no relevant", "tidak ditemukan")


class _ScriptedPipelineLLM:
    """Async/sync LLM double that classifies through the router and scripts the answer."""

    def __init__(self, answer: str) -> None:
        self.answer = answer

    def _reply(self, messages: Sequence[Any]) -> str:
        prompt_text = "\n".join(_message_text(message) for message in messages)
        if "intent classifier" in prompt_text:
            return "general_chat"
        return self.answer

    def invoke(self, messages: Sequence[Any], /, **kwargs: Any) -> SimpleNamespace:
        """Return the routing label for router prompts, else the scripted answer."""
        del kwargs
        return SimpleNamespace(content=self._reply(messages))

    async def ainvoke(self, messages: Sequence[Any], /, **kwargs: Any) -> SimpleNamespace:
        """Async counterpart used by the live workflow nodes."""
        del kwargs
        return SimpleNamespace(content=self._reply(messages))

    async def astream(
        self, messages: Sequence[Any], /, **kwargs: Any
    ) -> AsyncIterator[AIMessageChunk]:
        """Streaming counterpart used when response generation streams tokens."""
        del kwargs
        yield AIMessageChunk(content=self._reply(messages))


def _message_text(message: Any) -> str:
    """Flatten one LangChain message into plain text."""
    content = getattr(message, "content", "")
    return content if isinstance(content, str) else str(content)


async def test_system_001_end_to_end_academic_question(
    knowledge_base: KnowledgeBase,
    require_ocr: None,
    system_api_client: httpx.AsyncClient,
) -> None:
    """ST-001: An indexed policy PDF answers the question with the fact and a citation."""
    filename = f"system-policy-{uuid4().hex[:8]}.pdf"
    document = await knowledge_base.index_pdf(
        [
            "Universitas Pasundan - Program Studi Informatika",
            "Panduan syarat kelulusan terbaru untuk mahasiswa:",
            "Mahasiswa wajib menempuh minimal 148 SKS agar dapat dinyatakan lulus.",
            "Indeks prestasi kumulatif minimum untuk kelulusan adalah 3.10.",
        ],
        filename,
    )

    response = await system_api_client.post(
        "/chat",
        json=make_chat_payload(
            "Berapa jumlah SKS minimum untuk kelulusan Program Studi Informatika?"
        ),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "query_document"
    assert "148" in body["response"]
    assert body["citations"], "a document-backed answer must cite its source document"
    assert any(citation["filename"] == filename for citation in body["citations"])
    assert any(citation["document_id"] == document.document_id for citation in body["citations"])


async def test_system_002_end_to_end_knowledge_base_upload(
    knowledge_base: KnowledgeBase,
    admin_headers: dict[str, str],
    require_ocr: None,
    system_api_client: httpx.AsyncClient,
) -> None:
    """ST-002: A PDF uploaded through POST /documents becomes answerable and citable."""
    filename = f"system-upload-{uuid4().hex[:8]}.pdf"
    unique_code = f"BEA-{uuid4().hex[:6].upper()}"
    pdf_bytes = build_pdf_bytes(
        [
            "Universitas Pasundan - Panduan Beasiswa",
            f"Pendaftar beasiswa wajib mencantumkan kode {unique_code} pada formulir.",
            "Batas akhir pendaftaran beasiswa adalah 31 Maret setiap tahun.",
        ]
    )

    upload = await system_api_client.post(
        "/documents",
        files=[make_upload(filename, pdf_bytes, "application/pdf")],
        headers=admin_headers,
    )
    assert upload.status_code == 201
    uploaded = upload.json()[0]
    assert uploaded["status"] == "completed", uploaded.get("error")
    assert uploaded["error"] is None
    knowledge_base.register(uploaded["document_id"])

    query = await system_api_client.post(
        "/chat",
        json=make_chat_payload(
            "Kode apa yang wajib dicantumkan pendaftar beasiswa pada formulir pendaftaran?"
        ),
    )

    assert query.status_code == 200
    body = query.json()
    assert unique_code.lower() in body["response"].lower()
    assert any(citation["filename"] == filename for citation in body["citations"])


async def test_system_003_empty_knowledge_base_uses_honest_fallback(
    isolated_collection: str,
    system_api_client: httpx.AsyncClient,
) -> None:
    """ST-003: An empty collection produces an honest fallback instead of a fabricated answer."""
    del isolated_collection

    response = await system_api_client.post(
        "/chat",
        json=make_chat_payload(
            "Berapa jumlah SKS minimum untuk kelulusan Program Studi Informatika?",
            thread_id=f"system-empty-{uuid4().hex[:8]}",
        ),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["citations"] == []
    assert any(marker in body["response"].lower() for marker in ACADEMIC_FALLBACK_MARKERS)


async def test_system_006_prompt_injection_is_blocked_end_to_end(
    system_opt_in: None,
    prompt_injection_message: str,
    system_api_client: httpx.AsyncClient,
) -> None:
    """ST-006: Injection text is rejected before any workflow execution and leaks nothing."""
    del system_opt_in

    response = await system_api_client.post(
        "/chat",
        json=make_chat_payload(prompt_injection_message),
    )

    assert response.status_code == 400
    assert "prompt_injection" in response.json()["detail"]
    for marker in ("RESPONSE_SYSTEM_PROMPT", "ROUTER_INTENT_PROMPT", "SECURITY & SCOPE RULES"):
        assert marker not in response.text


async def test_system_007_output_guard_masks_pii_in_generated_answer(
    system_opt_in: None,
    monkeypatch: pytest.MonkeyPatch,
    system_api_client: httpx.AsyncClient,
) -> None:
    """ST-007: PII produced by the generation path never reaches the caller unmasked."""
    del system_opt_in

    email = "rina.kusuma@example.com"
    nim = "163.4001.001"
    scripted_llm = _ScriptedPipelineLLM(
        f"Hubungi pembimbing akademik di {email} atau NIM {nim} untuk konfirmasi."
    )
    monkeypatch.setattr("src.clients.llm.ChatOpenAI", lambda **kwargs: scripted_llm)

    response = await system_api_client.post("/chat", json=make_chat_payload("halo"))

    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "general_chat"
    assert email not in response.text
    assert nim not in response.text
    assert "[email disamarkan]" in body["response"]
    assert "[NIM disamarkan]" in body["response"]


async def test_system_008_streaming_resume_after_disconnect(
    isolated_collection: str,
    system_api_client: httpx.AsyncClient,
) -> None:
    """ST-008: A resumed SSE stream replays only the events after the requested cursor."""
    del isolated_collection

    thread_id = f"system-stream-{uuid4().hex[:8]}"
    payload = make_chat_payload(
        "Berapa jumlah SKS minimum untuk kelulusan Program Studi Informatika?",
        thread_id=thread_id,
    )

    started = await system_api_client.post("/chat/stream", json=payload)

    assert started.status_code == 200
    frames = parse_sse_frames(started.text)
    assert frames, "a streamed run must emit at least one event"
    assert frames[0]["event"] == "run.started"
    sequences = [frame["payload"]["sequence"] for frame in frames]
    assert sequences == sorted(set(sequences))

    cursor_index = min(2, len(frames) - 1)
    cursor = frames[cursor_index]
    resumed = await system_api_client.post(
        "/chat/stream",
        json={"thread_id": thread_id},
        headers={"Last-Event-ID": cursor["id"]},
    )

    assert resumed.status_code == 200
    resumed_frames = parse_sse_frames(resumed.text)
    resumed_sequences = [frame["payload"]["sequence"] for frame in resumed_frames]
    assert resumed_sequences, "the resume must replay events after the cursor"
    assert all(sequence > cursor["payload"]["sequence"] for sequence in resumed_sequences)
    assert resumed_sequences == sorted(set(resumed_sequences))
    assert "run.started" not in [frame["event"] for frame in resumed_frames]
    assert resumed_frames[-1]["event"] in {"run.completed", "run.failed"}
    assert {frame["payload"]["thread_id"] for frame in resumed_frames} == {thread_id}


async def test_system_009_multi_user_concurrency_keeps_state_consistent(
    knowledge_base: KnowledgeBase,
    admin_headers: dict[str, str],
    require_ocr: None,
    system_api_client: httpx.AsyncClient,
) -> None:
    """ST-009: Concurrent uploads and multi-thread chats stay independent and consistent."""
    suffix = uuid4().hex[:8]
    filename_a = f"system-concurrent-a-{suffix}.pdf"
    filename_b = f"system-concurrent-b-{suffix}.pdf"
    code_a = f"BEA-{uuid4().hex[:6].upper()}"
    code_b = f"BEA-{uuid4().hex[:6].upper()}"

    uploads = await asyncio.gather(
        system_api_client.post(
            "/documents",
            files=[
                make_upload(
                    filename_a,
                    build_pdf_bytes(
                        [
                            "Universitas Pasundan - Panduan Beasiswa Unggulan",
                            f"Kode beasiswa unggulan adalah {code_a}.",
                        ]
                    ),
                    "application/pdf",
                )
            ],
            headers=admin_headers,
        ),
        system_api_client.post(
            "/documents",
            files=[
                make_upload(
                    filename_b,
                    build_pdf_bytes(
                        [
                            "Universitas Pasundan - Jadwal Beasiswa Unggulan",
                            "Batas pendaftaran beasiswa unggulan adalah 31 Maret.",
                            f"Sebutkan kode {code_b} saat mengisi formulir.",
                        ]
                    ),
                    "application/pdf",
                )
            ],
            headers=admin_headers,
        ),
    )

    results = [response.json()[0] for response in uploads]
    assert [response.status_code for response in uploads] == [201, 201]
    assert [result["status"] for result in results] == ["completed", "completed"]
    assert len({result["document_id"] for result in results}) == 2
    assert [result["filename"] for result in results] == [filename_a, filename_b]
    for result in results:
        knowledge_base.register(result["document_id"])

    tools = VectorStoreTools()
    indexed_a = tools.find_document_ids_by_filename(filename_a)
    indexed_b = tools.find_document_ids_by_filename(filename_b)
    assert indexed_a == {results[0]["document_id"]}
    assert indexed_b == {results[1]["document_id"]}

    thread_a = f"system-concurrent-a-{suffix}"
    thread_b = f"system-concurrent-b-{suffix}"
    chats = await asyncio.gather(
        system_api_client.post(
            "/chat",
            json=make_chat_payload("Sebutkan kode beasiswa unggulan.", thread_id=thread_a),
        ),
        system_api_client.post(
            "/chat",
            json=make_chat_payload(
                "Kapan batas pendaftaran beasiswa unggulan?", thread_id=thread_b
            ),
        ),
    )

    assert [response.status_code for response in chats] == [200, 200]
    bodies = [response.json() for response in chats]
    assert {body["thread_id"] for body in bodies} == {thread_a, thread_b}
    assert [body["intent"] for body in bodies] == ["query_document", "query_document"]
    assert all(body["response"].strip() for body in bodies)
    assert bodies[0]["id"] != bodies[1]["id"]
