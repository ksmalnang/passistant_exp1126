"""Unit tests for multi-turn fixture loading, judge input building, and live pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.eval.multiturn.models import ConversationSample, TurnResult, TurnSample
from src.eval.multiturn.pipeline import (
    UPSTREAM_FAILURE_REASON,
    MultiTurnLivePipeline,
    apply_multiturn_fixtures,
    build_turn_judge_input,
    load_multiturn_fixtures,
)
from src.eval.openrouter import Usage
from src.telemetry import current_run
from src.utils.state import AgentState


def test_build_turn_judge_input_priority_and_history_window() -> None:
    prior = [
        TurnResult(
            turn_index=i,
            turn=TurnSample(user_input=f"Q{i}", reference=f"R{i}"),
            response=f"Jawaban {i} [1].",
            retrieved_contexts=[],
        )
        for i in range(1, 5)
    ]

    # Standalone query takes top priority over history.
    with_standalone = TurnSample(
        user_input="Kalau itu?",
        standalone_query="Berapa SKS praktikum semester III?",
        reference="3 SKS.",
    )
    assert build_turn_judge_input(prior, with_standalone) == "Berapa SKS praktikum semester III?"

    # Turn 1 without standalone_query uses raw user_input.
    first = TurnSample(user_input="Apa syarat cuti?", reference="Syarat...")
    assert build_turn_judge_input([], first) == "Apa syarat cuti?"

    # Turn > 1 without standalone_query includes at most the last 3 turns (6 messages),
    # with citations stripped from assistant responses.
    followup = TurnSample(user_input="Kalau jadwalnya?", reference="1 Juli.")
    prompt = build_turn_judge_input(prior, followup)
    assert "User: Q1" not in prompt
    assert "User: Q2" in prompt
    assert "Assistant: Jawaban 2" in prompt
    assert "[1]" not in prompt
    assert "User: Q4" in prompt
    assert prompt.endswith("Current user question: Kalau jadwalnya?")


def test_load_and_apply_fixtures_all_three_formats(tmp_path: Path) -> None:
    conv = ConversationSample(
        id="c_01",
        turns=(
            TurnSample(user_input="Pertanyaan 1?", reference="Ref 1."),
            TurnSample(user_input="Pertanyaan 2?", reference="Ref 2."),
        ),
    )

    # Format A: fixture JSON with turns object
    fmt_a = tmp_path / "fixture.json"
    fmt_a.write_text(
        json.dumps(
            {
                "c_01": {
                    "turns": [
                        {
                            "response": "Ans 1 [1]",
                            "retrieved_contexts": ["ctx1"],
                            "follow_up": False,
                        },
                        {
                            "response": "Ans 2 [1]",
                            "retrieved_contexts": ["ctx2"],
                            "follow_up": True,
                        },
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    res_a = apply_multiturn_fixtures([conv], load_multiturn_fixtures(fmt_a))
    assert [t.response for t in res_a[0].turns] == ["Ans 1 [1]", "Ans 2 [1]"]
    assert [t.follow_up for t in res_a[0].turns] == [False, True]

    # Format B: prior multi-turn evaluation report JSON
    fmt_b = tmp_path / "report.json"
    fmt_b.write_text(
        json.dumps(
            {
                "evaluation_type": "multi_turn",
                "conversations": [
                    {
                        "id": "c_01",
                        "turns": [
                            {"turn_index": 1, "response": "Rep 1", "retrieved_contexts": ["c1"]},
                            {"turn_index": 2, "response": "Rep 2", "retrieved_contexts": ["c2"]},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    res_b = apply_multiturn_fixtures([conv], load_multiturn_fixtures(fmt_b))
    assert [t.response for t in res_b[0].turns] == ["Rep 1", "Rep 2"]

    # Format C: turns.jsonl from scripts/rag_evaluation.py (out-of-order rows sorted by turn)
    fmt_c = tmp_path / "turns.jsonl"
    fmt_c.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "c_01",
                        "turn": 2,
                        "question": "Pertanyaan 2?",
                        "response": "Captured 2",
                        "error": None,
                        "intent": "query_document",
                        "resolved_query": "resolved 2",
                        "final_chunks": [
                            {
                                "chunk_id": "d1:chunk:2",
                                "document_id": "d1",
                                "text": "snippet 2",
                                "start_char": 10,
                                "end_char": 19,
                            }
                        ],
                    }
                ),
                json.dumps(
                    {
                        "id": "c_01",
                        "turn": 1,
                        "question": "Pertanyaan 1?",
                        "response": "Captured 1",
                        "error": None,
                        "intent": "query_document",
                        "resolved_query": "resolved 1",
                        "final_chunks": [{"chunk_id": "d1:chunk:1", "text": "snippet 1"}],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_c = apply_multiturn_fixtures([conv], load_multiturn_fixtures(fmt_c))
    assert [t.response for t in res_c[0].turns] == ["Captured 1", "Captured 2"]
    assert res_c[0].turns[1].retrieved_contexts == ["snippet 2"]
    assert res_c[0].turns[1].retrieved_chunks[0]["in_context"] is True


def test_apply_fixtures_rejects_turns_jsonl_question_mismatch(tmp_path: Path) -> None:
    conv = ConversationSample(
        id="c_01",
        turns=(TurnSample(user_input="Pertanyaan baru?", reference="Ref."),),
    )
    turns_jsonl = tmp_path / "turns.jsonl"
    turns_jsonl.write_text(
        json.dumps(
            {
                "id": "c_01",
                "turn": 1,
                "question": "Pertanyaan lama?",
                "response": "Jawaban lama",
                "final_chunks": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="question mismatch"):
        apply_multiturn_fixtures([conv], load_multiturn_fixtures(turns_jsonl))


async def test_live_pipeline_clears_stale_resolved_query_and_harvests_decision_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turn 2 general_chat must not inherit stale resolved_query from Turn 1 retrieval."""
    conv = ConversationSample(
        id="c_stale",
        turns=(
            TurnSample(user_input="Berapa SKS semester 3?", reference="18 SKS."),
            TurnSample(user_input="Makasih!", metadata={"turn_type": "chitchat"}),
        ),
    )
    usage = Usage()
    pipeline = MultiTurnLivePipeline(usage=usage)
    pipeline._retriever = object()
    pipeline._response_llm = object()

    seen_sessions: list[str] = []

    class FakeAgent:
        def __init__(self, session_id: str, turn_trace: dict[str, Any]) -> None:
            self._session_id = session_id
            self._trace = turn_trace
            self._turn = 0

        async def chat_with_state(self, message: str) -> AgentState:
            self._turn += 1
            seen_sessions.append(self._session_id)
            run = current_run()
            assert run is not None
            if self._turn == 1:
                # Two Jev calls on the same model in one turn.
                run.record_tokens("typesafe/jev-1.13", input_tokens=40, output_tokens=5, cost=0.001)
                run.record_tokens("typesafe/jev-1.13", input_tokens=30, output_tokens=5, cost=0.001)
                self._trace["retrieval_called"] = True
                self._trace["resolved_query"] = "beban studi semester III"
                self._trace["follow_up"] = False
                self._trace["final_chunks"] = [{"chunk_id": "c1", "text": "Total 18 SKS"}]
                return AgentState(
                    session_id=self._session_id,
                    current_intent="query_document",
                    resolved_query="beban studi semester III",
                    draft_response="Total 18 SKS [1].",
                    retrieved_chunks=[{"chunk_id": "c1", "text": "Total 18 SKS"}],
                )
            # Simulate LangGraph keep_latest_text retaining Turn 1's resolved_query on general_chat.
            self._trace["final_chunks"] = []
            return AgentState(
                session_id=self._session_id,
                current_intent="general_chat",
                resolved_query="beban studi semester III",
                draft_response="Sama-sama!",
                retrieved_chunks=[],
            )

    monkeypatch.setattr(pipeline, "initialize", lambda: None)
    monkeypatch.setattr(
        pipeline,
        "_build_session_agent",
        lambda session_id, trace: FakeAgent(session_id, trace),
    )

    result = await pipeline.run_one(conv)
    assert len(set(seen_sessions)) == 1
    assert result.turns[0].resolved_query == "beban studi semester III"
    assert result.turns[0].follow_up is False
    assert result.turns[1].intent == "general_chat"
    assert result.turns[1].resolved_query is None
    assert result.turns[1].follow_up is None
    assert result.turns[1].retrieved_contexts == []
    # Both Jev decision calls must be counted distinctly in chat_requests.
    assert usage.chat_requests == 2
    assert usage.total_tokens == 80
    assert usage.cost_usd == pytest.approx(0.002)


async def test_live_pipeline_captures_raw_402_before_sanitization_and_aborts_remaining_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turn 2 raw 402 error must survive safe_error_message(), trigger fail-fast, and abort turn 3."""
    conv = ConversationSample(
        id="c_abort",
        turns=(
            TurnSample(user_input="Q1", reference="R1"),
            TurnSample(user_input="Q2", reference="R2"),
            TurnSample(user_input="Q3", reference="R3"),
        ),
    )
    credit_events: list[str] = []
    pipeline = MultiTurnLivePipeline(on_credits_exhausted=credit_events.append)
    executed_turns: list[str] = []

    class FakeAgent:
        def __init__(self, session_id: str, turn_trace: dict[str, Any]) -> None:
            self._session_id = session_id
            self._trace = turn_trace

        async def chat_with_state(self, message: str) -> AgentState:
            executed_turns.append(message)
            if message == "Q1":
                self._trace["retrieval_called"] = True
                self._trace["resolved_query"] = "Q1"
                self._trace["follow_up"] = False
                self._trace["final_chunks"] = [{"chunk_id": "c1", "text": "ctx1"}]
                return AgentState(
                    session_id=self._session_id,
                    current_intent="query_document",
                    draft_response="Ans 1.",
                    retrieved_chunks=[{"chunk_id": "c1", "text": "ctx1"}],
                )
            # Simulate ObservedErrorHandler capturing raw HTTP 402 before ErrorHandlerNode sanitizes it.
            self._trace["raw_error"] = "Error code: 402 - Insufficient credits"
            return AgentState(
                session_id=self._session_id,
                error="The chat run failed unexpectedly.",
                draft_response="The chat run failed unexpectedly.",
            )

    monkeypatch.setattr(pipeline, "initialize", lambda: None)
    monkeypatch.setattr(
        pipeline,
        "_build_session_agent",
        lambda session_id, trace: FakeAgent(session_id, trace),
    )

    result = await pipeline.run_one(conv)
    assert executed_turns == ["Q1", "Q2"]
    assert result.turns[0].response == "Ans 1."
    assert result.turns[0].failures == {}
    assert result.turns[1].failures == {"pipeline": "Error code: 402 - Insufficient credits"}
    assert result.turns[1].response == ""
    assert result.turns[2].failures == {"pipeline": UPSTREAM_FAILURE_REASON}
    assert result.turns[2].response == ""
    assert credit_events == ["Error code: 402 - Insufficient credits"]


async def test_observed_retriever_and_error_handler_preserve_raw_402_through_real_graph() -> None:
    """Real LangGraph wiring must surface HTTP 402 from retriever before safe_error_message masks it."""
    from langchain_core.messages import AIMessage

    class FailingRetriever:
        retrieval_strategy = "similarity"

        async def search_many(self, **_: Any) -> list[list[dict[str, Any]]]:
            raise RuntimeError("Error code: 402 - Insufficient credits")

    class DummyLLM:
        async def ainvoke(self, *args: Any, **kwargs: Any) -> AIMessage:
            return AIMessage(content="ok")

    from src.services.response_generation import CitationBuilder

    conv = ConversationSample(
        id="c_real_graph",
        turns=(
            TurnSample(user_input="Berapa syarat SKS skripsi?", reference="138 SKS."),
            TurnSample(user_input="Kalau jadwalnya?", reference="Sesuai kalender."),
        ),
    )
    credit_events: list[str] = []
    pipeline = MultiTurnLivePipeline(on_credits_exhausted=credit_events.append)
    pipeline._retriever = FailingRetriever()
    pipeline._response_llm = DummyLLM()
    pipeline._rewrite_llm = None
    pipeline._citation_builder = CitationBuilder(limit=5)
    pipeline._decision_client = None

    result = await pipeline.run_one(conv)
    assert result.turns[0].failures == {"pipeline": "Error code: 402 - Insufficient credits"}
    assert result.turns[1].failures == {"pipeline": UPSTREAM_FAILURE_REASON}
    assert credit_events == ["Error code: 402 - Insufficient credits"]


async def test_live_pipeline_checkpointer_deserializes_citations_under_strict_msgpack(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Turn 2 checkpoint load must deserialize Turn 1 Citations without unregistered-type warnings."""
    from langchain_core.messages import AIMessage

    from src.services.response_generation import CitationBuilder

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")

    class StubRetriever:
        retrieval_strategy = "similarity"

        async def search_many(self, queries: list[str], **_: Any) -> list[list[dict[str, Any]]]:
            chunk = {
                "chunk_id": "doc1:chunk:0",
                "document_id": "doc1",
                "filename": "kurikulum.pdf",
                "text": "Total beban studi semester III adalah 18 SKS.",
                "score": 0.9,
                "source_locations": [{"page": 0}],
            }
            return [[dict(chunk)] for _ in queries]

        async def retain_current_chunks(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return list(chunks)

    class StubLLM:
        async def ainvoke(self, *args: Any, **kwargs: Any) -> AIMessage:
            return AIMessage(content="Total beban studi semester III adalah 18 SKS [1].")

    conv = ConversationSample(
        id="c_strict_ckpt",
        turns=(
            TurnSample(user_input="Berapa SKS semester III?", reference="18 SKS."),
            TurnSample(user_input="Dari jumlah itu, berapa praktikumnya?", reference="3 SKS."),
        ),
    )
    pipeline = MultiTurnLivePipeline()
    pipeline._retriever = StubRetriever()
    pipeline._response_llm = StubLLM()
    pipeline._rewrite_llm = None
    pipeline._citation_builder = CitationBuilder(limit=5)
    pipeline._decision_client = None

    with caplog.at_level("WARNING", logger="langgraph.checkpoint.serde.jsonplus"):
        result = await pipeline.run_one(conv)

    assert all(not turn.failures for turn in result.turns)
    assert len(result.turns[0].citations) == 1
    assert not any("unregistered type" in rec.getMessage() for rec in caplog.records)
