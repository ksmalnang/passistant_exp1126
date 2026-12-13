"""Unit tests for the grounding editor."""

from __future__ import annotations

from types import SimpleNamespace

from src.services.response_generation import GroundedAnswerEditor


class _LLM:
    def __init__(self, content: str) -> None:
        self.content = content
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> SimpleNamespace:
        self.prompts.append(prompt)
        return SimpleNamespace(content=self.content)


def test_editor_returns_the_llm_edit() -> None:
    llm = _LLM("Jawaban yang didukung [1].")
    editor = GroundedAnswerEditor(llm_provider=lambda: llm)

    assert editor.edit("Draft panjang.", ["excerpt"]) == "Jawaban yang didukung [1]."
    assert "Draft panjang." in llm.prompts[0]
    assert "excerpt" in llm.prompts[0]


def test_editor_returns_the_draft_when_the_edit_is_empty() -> None:
    editor = GroundedAnswerEditor(llm_provider=lambda: _LLM("  "))

    assert editor.edit("Draft panjang.", ["excerpt"]) == "Draft panjang."


def test_editor_returns_the_draft_when_the_model_fails() -> None:
    def failing_provider():
        raise RuntimeError("provider down")

    editor = GroundedAnswerEditor(llm_provider=failing_provider)

    assert editor.edit("Draft panjang.", ["excerpt"]) == "Draft panjang."


def test_editor_without_excerpts_skips_the_model() -> None:
    llm = _LLM("not used")
    editor = GroundedAnswerEditor(llm_provider=lambda: llm)

    assert editor.edit("Draft panjang.", []) == "Draft panjang."
    assert llm.prompts == []


async def test_response_node_and_editor_use_async_ainvoke() -> None:
    from langchain_core.messages import HumanMessage

    from src.services.response_generation import ResponseGenerationService
    from src.utils.nodes.response import ResponseNode
    from src.utils.state import AgentState

    class _AsyncOnlyLLM:
        def __init__(self, content: str) -> None:
            self.content = content
            self.calls = 0

        def invoke(self, messages: object) -> SimpleNamespace:
            raise AssertionError("ResponseNode must run through ainvoke, not blocking invoke")

        async def ainvoke(self, messages: object) -> SimpleNamespace:
            self.calls += 1
            return SimpleNamespace(content=self.content)

    response_llm = _AsyncOnlyLLM("Draft 120 SKS [1].")
    editor_llm = _AsyncOnlyLLM("Syarat kelulusan 144 SKS [1].")
    service = ResponseGenerationService(
        llm_provider=lambda: response_llm,
        grounding_editor=GroundedAnswerEditor(llm_provider=lambda: editor_llm),
    )
    node = ResponseNode(service=service)
    state = AgentState(
        session_id="async-response-test",
        messages=[HumanMessage(content="Berapa SKS lulus?")],
        current_intent="query_document",
        retrieved_chunks=[
            {"chunk_id": "c1", "filename": "rule.pdf", "text": "144 SKS", "score": 0.9}
        ],
    )

    update = await node.run(state)

    assert response_llm.calls == 1
    assert editor_llm.calls == 1
    assert update["draft_response"] == "Syarat kelulusan 144 SKS [1]."
