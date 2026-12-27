"""Unit tests for retrieval query preparation."""

import asyncio
from types import SimpleNamespace
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from src.utils.nodes.retrieval import RetrievalNode
from src.utils.state import AgentState


class _RewriteLLM:
    """Async-only rewrite double; a synchronous call fails the test."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.prompts: list[str] = []

    def invoke(self, messages: Any, /, **kwargs: Any) -> Any:
        raise AssertionError("query rewrite must run through ainvoke")

    async def ainvoke(self, messages: Any, /, **kwargs: Any) -> Any:
        self.prompts.append(str(messages[0].content))
        return SimpleNamespace(content=self.answer)


class _RecordingRetriever:
    """DocumentRetriever double that records the query variants it receives."""

    retrieval_strategy = "similarity"
    reranker_model = None
    reranker_candidate_multiplier = 3

    def __init__(self) -> None:
        self.searched: list[list[str]] = []
        self.document_types: list[Any] = []

    async def search_similar(
        self,
        query: str,
        document_type: Any = None,
        top_k: int = 5,
        score_threshold: float = 0.2,
    ) -> list[dict]:
        return []

    async def search_many(
        self,
        queries: list[str],
        document_type: Any = None,
        top_k: int = 5,
        score_threshold: float = 0.2,
    ) -> list[list[dict]]:
        self.searched.append(list(queries))
        self.document_types.append(document_type)
        return [[] for _ in queries]


class _RankedRetriever:
    """Retriever double returning the same ranked chunks for every query variant."""

    retrieval_strategy = "similarity"
    reranker_model = None
    reranker_candidate_multiplier = 3

    def __init__(self, count: int) -> None:
        self.count = count

    async def retain_current_chunks(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return chunks

    async def search_many(
        self,
        queries: list[str],
        document_type: Any = None,
        top_k: int = 5,
        score_threshold: float = 0.2,
    ) -> list[list[dict]]:
        return [
            [
                {
                    "chunk_id": f"chunk-{index}",
                    "document_id": "doc-1",
                    "filename": "Pedoman.pdf",
                    "text": f"excerpt {index}",
                    "score": 0.9 - index * 0.01,
                    "final_score": 0.9 - index * 0.01,
                }
                for index in range(self.count)
            ]
            for _ in queries
        ]


class _RewriteOverlapRetriever:
    """Retriever double whose only chunk overlaps the rewritten query."""

    retrieval_strategy = "similarity"
    reranker_model = None
    reranker_candidate_multiplier = 3

    async def search_many(
        self,
        queries: list[str],
        document_type: Any = None,
        top_k: int = 5,
        score_threshold: float = 0.2,
    ) -> list[list[dict]]:
        return [
            [
                {
                    "chunk_id": "chunk-1",
                    "document_id": "doc-1",
                    "filename": "Pedoman.pdf",
                    "text": "Syarat cuti akademik adalah ...",
                    "score": 0.4,
                    "final_score": 0.4,
                }
            ]
            for _ in queries
        ]


class _FollowUpDecision:
    """Follow-up classifier double with a fixed verdict."""

    def __init__(self, verdict: bool | None) -> None:
        self.verdict = verdict
        self.calls: list[tuple[str, str, str | None]] = []

    async def needs_previous_context(
        self,
        question: str,
        history: str,
        *,
        session_id: str | None = None,
    ) -> bool | None:
        self.calls.append((question, history, session_id))
        return self.verdict


def _document_state(query: str) -> AgentState:
    return AgentState(
        session_id="retrieval-test",
        current_intent="query_document",
        requires_retrieval=True,
        retrieval_query=query,
    )


def _node(answer: str) -> tuple[RetrievalNode, _RecordingRetriever, _RewriteLLM]:
    retriever = _RecordingRetriever()
    llm = _RewriteLLM(answer)
    return RetrievalNode(retriever=retriever, llm_provider=lambda: llm), retriever, llm


async def test_unit_retrieval_rewrites_async_and_batches_variants() -> None:
    """One batched search receives the original question plus the rewrite."""
    node, retriever, llm = _node("syarat perwalian pembayaran dpp")

    update = await node.run(_document_state("Kak, kalau aku telat bayar DPP, bisa ikut perwalian?"))

    assert retriever.searched == [
        [
            "Kak, kalau aku telat bayar DPP, bisa ikut perwalian?",
            "syarat perwalian pembayaran dpp",
        ]
    ]
    assert len(llm.prompts) == 1
    assert update["retrieved_chunks"] == []


async def test_unit_retrieval_caps_generated_query_variants() -> None:
    """Setting max_query_variants=2 drops a third expanded variant."""
    node, retriever, _ = _node("cuti")
    node.max_query_variants = 2

    await node.run(_document_state("Bisakah saya mengambil cuti?"))

    assert retriever.searched == [["Bisakah saya mengambil cuti?", "cuti"]]


async def test_unit_retrieval_retains_expanded_third_variant_by_default() -> None:
    """Default Settings max_query_variants=3 keeps original, rewrite, and expansion."""
    from src.config import Settings

    defaults = Settings(_env_file=None)  # type: ignore[call-arg]
    assert defaults.RETRIEVAL_MAX_QUERY_VARIANTS == 3
    assert defaults.RETRIEVAL_CANDIDATE_MULTIPLIER == 4

    node, retriever, _ = _node("syarat cuti semester 5")
    node.max_query_variants = defaults.RETRIEVAL_MAX_QUERY_VARIANTS

    await node.run(_document_state("Kak, gimana syarat cuti di semester 5?"))

    assert retriever.searched == [
        [
            "Kak, gimana syarat cuti di semester 5?",
            "syarat cuti semester 5",
            "syarat cuti semester V cuti akademik",
        ]
    ]


async def test_unit_retrieval_rewrite_receives_prior_turn() -> None:
    """The rewrite prompt carries the previous turn so references can be resolved."""
    node, _, llm = _node("syarat mata kuliah pilihan semester lima")
    state = _document_state("kalau yang semester lima?")
    state.messages.append(HumanMessage(content="berapa syarat mata kuliah pilihan?"))
    state.messages.append(AIMessage(content="Minimal 24 SKS."))

    await node.run(state)

    assert "berapa syarat mata kuliah pilihan?" in llm.prompts[0]
    assert "kalau yang semester lima?" in llm.prompts[0]


async def test_unit_retrieval_bounds_rewrite_prompt_input() -> None:
    """A long pasted message is truncated before reaching the rewrite model."""
    node, _, llm = _node("ringkas")
    limit = RetrievalNode._REWRITE_INPUT_LIMIT

    await node.run(_document_state("a" * (limit + 200)))

    assert "a" * limit in llm.prompts[0]
    assert "a" * (limit + 1) not in llm.prompts[0]


async def test_unit_retrieval_exposes_all_ranked_chunks_up_to_top_k() -> None:
    """Response generation receives top_k chunks rather than a fixed five."""
    retriever = _RankedRetriever(count=8)
    node = RetrievalNode(retriever=retriever, llm_provider=lambda: _RewriteLLM("rewrite"))
    node.top_k = 8

    update = await node.run(_document_state("Berapa SKS minimal untuk lulus?"))

    assert len(update["retrieved_chunks"]) == 8


async def test_unit_retrieval_confidence_uses_the_rewritten_query() -> None:
    """A referential fragment does not depress confidence when the rewrite matches the evidence."""
    node = RetrievalNode(
        retriever=_RewriteOverlapRetriever(),
        llm_provider=lambda: _RewriteLLM("syarat cuti akademik"),
    )

    update = await node.run(_document_state("kalau yang tadi gimana?"))

    assert update["response_confidence"] >= 0.45
    assert update["retrieval_warning"] is None


async def test_unit_retrieval_searches_only_rewrite_for_referential_follow_up() -> None:
    """A referential fragment is not sent to the index as its own query."""
    node, retriever, _ = _node("syarat cuti akademik")
    state = _document_state("kalau yang tadi gimana?")
    state.resolved_query = "aturan cuti akademik"

    await node.run(state)

    assert retriever.searched == [["syarat cuti akademik"]]


async def test_unit_retrieval_first_turn_is_never_follow_up() -> None:
    """A first turn without prior context keeps both original and rewritten queries."""
    node, retriever, _ = _node("aturan cuti akademik")

    await node.run(_document_state("Halo, saya mau tanya soal aturan cuti kuliah."))

    assert retriever.searched == [
        ["Halo, saya mau tanya soal aturan cuti kuliah.", "aturan cuti akademik"]
    ]


async def test_unit_retrieval_rewrite_receives_previous_resolved_query() -> None:
    """The rewrite prompt carries the canonical query from the previous turn."""
    node, _, llm = _node("syarat cuti akademik semester lima")
    state = _document_state("kalau semester lima?")
    state.resolved_query = "syarat cuti akademik"

    await node.run(state)

    assert "Previous resolved query: syarat cuti akademik" in llm.prompts[0]


async def test_unit_retrieval_keeps_previous_all_scope_for_follow_up() -> None:
    """A follow-up stays in the broad document scope used by the previous turn."""
    node, retriever, _ = _node("cuti")
    state = _document_state("kalau semester lima?")
    state.retrieval_scope = "all"

    await node.run(state)

    assert retriever.document_types == [None]


async def test_unit_retrieval_ignores_legacy_transcript_scope_for_follow_up() -> None:
    """A legacy personal-record scope cannot restrict academic document retrieval."""
    node, retriever, _ = _node("cuti")
    state = _document_state("kalau semester lalu?")
    state.current_intent = "query_document"
    state.retrieval_scope = "transcript"

    await node.run(state)

    assert retriever.document_types == [None]


async def test_unit_retrieval_does_not_match_nim_inside_minimal() -> None:
    """A policy word containing 'nim' is not treated as a personal record term."""
    node, retriever, _ = _node("cuti")
    state = _document_state("kalau minimal SKS?")
    state.retrieval_scope = "all"

    await node.run(state)

    assert retriever.document_types == [None]


async def test_unit_retrieval_widens_transcript_scope_for_policy_follow_up() -> None:
    """An explicit policy follow-up leaves a transcript-only scope."""
    node, retriever, _ = _node("cuti")
    state = _document_state("kalau batas SKS?")
    state.retrieval_scope = "transcript"

    await node.run(state)

    assert retriever.document_types == [None]


async def test_unit_retrieval_widens_scope_for_new_policy_topic() -> None:
    """A short new policy topic does not inherit a transcript-only scope."""
    node, retriever, _ = _node("cuti")
    state = _document_state("kalau soal cuti?")
    state.retrieval_scope = "transcript"

    await node.run(state)

    assert retriever.document_types == [None]


async def test_unit_retrieval_does_not_filter_personal_follow_up_to_transcripts() -> None:
    """Personal wording does not activate a transcript-only lookup."""
    node, retriever, _ = _node("cuti")
    state = _document_state("kalau nilai saya?")
    state.retrieval_scope = "all"

    await node.run(state)

    assert retriever.document_types == [None]


async def test_unit_retrieval_pins_previous_evidence_for_follow_up() -> None:
    """The previous turn's top evidence stays in the follow-up's result set."""
    retriever = _RankedRetriever(count=3)
    node = RetrievalNode(
        retriever=retriever,
        llm_provider=lambda: _RewriteLLM("syarat cuti akademik"),
    )
    node.top_k = 4
    state = _document_state("kalau yang tadi gimana?")
    state.conversation_evidence = [
        {"chunk_id": "chunk-0", "filename": "Pedoman.pdf", "text": "same", "final_score": 0.9},
        {"chunk_id": "old-2", "filename": "Old.pdf", "text": "prior rule", "final_score": 0.8},
    ]

    update = await node.run(state)

    assert [chunk["chunk_id"] for chunk in update["retrieved_chunks"]] == [
        "old-2",
        "chunk-0",
        "chunk-1",
        "chunk-2",
    ]
    assert update["retrieved_chunks"][0]["carried_forward"] is True
    assert "carried_forward" not in update["retrieved_chunks"][1]


async def test_unit_retrieval_does_not_pin_evidence_for_new_topic() -> None:
    """A self-contained new question does not carry over the previous evidence."""
    retriever = _RankedRetriever(count=2)
    node = RetrievalNode(
        retriever=retriever,
        llm_provider=lambda: _RewriteLLM("syarat cuti akademik"),
    )
    node.top_k = 4
    state = _document_state("Berapa SKS minimal untuk lulus?")
    state.conversation_evidence = [{"chunk_id": "old-1", "text": "old", "final_score": 0.8}]

    update = await node.run(state)

    assert all("carried_forward" not in chunk for chunk in update["retrieved_chunks"])


async def test_unit_follow_up_evidence_competes_in_joint_ranking(monkeypatch) -> None:
    from src.config import get_settings

    monkeypatch.setattr(get_settings(), "GRAPH_RAG_ENABLED", False)

    class Retriever(_RankedRetriever):
        retrieval_strategy = "reranker"

        async def search_many(self, queries, **kwargs):
            assert kwargs["rerank"] is False
            return await super().search_many(queries)

        async def rank_candidates(self, query, results):
            assert {c["chunk_id"] for c in results} == {"old-graph", "chunk-0"}
            assert query == "syarat cuti akademik"
            ranked = []
            for chunk in sorted(results, key=lambda c: c["chunk_id"] == "old-graph"):
                score = 0.01 if chunk["chunk_id"] == "old-graph" else 0.9
                ranked.append(
                    {**chunk, "score": score, "reranker_score": score, "final_score": score}
                )
            return ranked

        async def expand_neighbors(self, results):
            return results

    node = RetrievalNode(
        retriever=Retriever(count=1), llm_provider=lambda: _RewriteLLM("syarat cuti akademik")
    )
    node.top_k = 1
    state = _document_state("kalau yang tadi gimana?")
    state.conversation_evidence = [
        {"chunk_id": "old-graph", "text": "old", "score": 0.99, "origin": "graph"}
    ]
    update = await node.run(state)
    assert "error" not in update
    assert [c["chunk_id"] for c in update["retrieved_chunks"]] == ["chunk-0"]


async def test_unit_retrieval_does_not_pin_evidence_for_explicit_topic_change() -> None:
    """A follow-up that names a new policy topic does not carry the old evidence."""
    retriever = _RankedRetriever(count=2)
    node = RetrievalNode(
        retriever=retriever,
        llm_provider=lambda: _RewriteLLM("batas SKS"),
    )
    node.top_k = 4
    state = _document_state("kalau batas SKS?")
    state.conversation_evidence = [{"chunk_id": "old-1", "text": "old", "final_score": 0.8}]

    update = await node.run(state)

    assert all("carried_forward" not in chunk for chunk in update["retrieved_chunks"])


async def test_unit_retrieval_does_not_treat_punya_as_a_reference() -> None:
    """A self-contained question containing 'punya' is not a follow-up."""
    retriever = _RankedRetriever(count=2)
    node = RetrievalNode(
        retriever=retriever,
        llm_provider=lambda: _RewriteLLM("syarat KIP"),
    )
    node.top_k = 4
    state = _document_state("Apa syarat punya KIP?")
    state.conversation_evidence = [{"chunk_id": "old-1", "text": "old", "final_score": 0.8}]

    update = await node.run(state)

    assert all("carried_forward" not in chunk for chunk in update["retrieved_chunks"])


async def test_unit_retrieval_skips_jev_without_prior_context() -> None:
    """First-turn questions without history or memory skip the Jev HTTP call."""
    retriever = _RecordingRetriever()
    classifier = _FollowUpDecision(True)
    node = RetrievalNode(
        retriever=retriever,
        llm_provider=lambda: _RewriteLLM("syarat cuti akademik"),
        follow_up_classifier=classifier,
    )

    await node.run(_document_state("Apa syarat cuti akademik?"))

    assert classifier.calls == []
    assert retriever.searched == [["Apa syarat cuti akademik?", "syarat cuti akademik"]]


async def test_unit_retrieval_uses_jev_follow_up_verdict() -> None:
    """Jev can mark a question as needing previous context when history exists."""
    retriever = _RecordingRetriever()
    classifier = _FollowUpDecision(True)
    node = RetrievalNode(
        retriever=retriever,
        llm_provider=lambda: _RewriteLLM("syarat cuti akademik"),
        follow_up_classifier=classifier,
    )
    state = _document_state("Apa syarat cuti akademik?")
    state.messages.append(HumanMessage(content="Info perwalian dong"))
    state.messages.append(AIMessage(content="Silakan cek panduan."))
    state.messages.append(HumanMessage(content="Apa syarat cuti akademik?"))

    await node.run(state)

    assert retriever.searched == [["syarat cuti akademik"]]
    assert classifier.calls[0][0] == "Apa syarat cuti akademik?"


async def test_unit_retrieval_jev_false_keeps_original_and_rewrite() -> None:
    """Jev can override the heuristic and treat a fragment as self-contained."""
    retriever = _RecordingRetriever()
    classifier = _FollowUpDecision(False)
    node = RetrievalNode(
        retriever=retriever,
        llm_provider=lambda: _RewriteLLM("syarat cuti akademik"),
        follow_up_classifier=classifier,
    )
    state = _document_state("kalau yang tadi gimana?")
    state.resolved_query = "topik sebelumnya"

    await node.run(state)

    assert retriever.searched == [["kalau yang tadi gimana?", "syarat cuti akademik"]]


async def test_unit_retrieval_falls_back_to_heuristic_when_jev_is_uncertain() -> None:
    """An uncertain Jev verdict leaves the decision to the rule-based fallback."""
    retriever = _RecordingRetriever()
    classifier = _FollowUpDecision(None)
    node = RetrievalNode(
        retriever=retriever,
        llm_provider=lambda: _RewriteLLM("syarat cuti akademik"),
        follow_up_classifier=classifier,
    )
    state = _document_state("kalau yang tadi gimana?")
    state.resolved_query = "topik sebelumnya"

    await node.run(state)

    assert retriever.searched == [["syarat cuti akademik"]]


async def test_unit_cross_query_rrf_promotes_consensus_candidate(monkeypatch) -> None:
    """A chunk corroborated across multiple variants outranks a single-variant spike."""
    from src.config import get_settings

    monkeypatch.setattr(get_settings(), "GRAPH_RAG_ENABLED", False)
    seen_pool: list[str] = []

    class ConsensusRetriever:
        retrieval_strategy = "reranker"

        async def retain_current_chunks(self, chunks):
            return chunks

        async def search_many(self, queries, **kwargs):
            return [
                [
                    {"chunk_id": "spike-1", "text": "s1", "score": 0.99},
                    {"chunk_id": "consensus", "text": "c", "score": 0.50},
                ],
                [
                    {"chunk_id": "spike-2", "text": "s2", "score": 0.98},
                    {"chunk_id": "consensus", "text": "c", "score": 0.50},
                ],
                [
                    {"chunk_id": "spike-3", "text": "s3", "score": 0.97},
                    {"chunk_id": "consensus", "text": "c", "score": 0.50},
                ],
            ][: len(queries)]

        async def rank_candidates(self, query, results):
            seen_pool[:] = [r["chunk_id"] for r in results]
            return [{**r, "score": 0.8, "reranker_score": 0.8, "final_score": 0.8} for r in results]

        async def expand_neighbors(self, results):
            return results

    node = RetrievalNode(
        retriever=ConsensusRetriever(),  # type: ignore[arg-type]
        llm_provider=lambda: _RewriteLLM("syarat cuti semester 5"),
    )
    node.top_k = 1
    node.candidate_multiplier = 2

    await node.run(_document_state("Kak, gimana syarat cuti di semester 5?"))

    assert seen_pool[0] == "consensus"


async def test_unit_follow_up_seeds_graph_from_fresh_hits_without_evicting_pool() -> None:
    """GraphRAG seeds come from fresh Qdrant hits, and follow-up evidence adds to the pool."""
    graph_seed_inputs: list[str] = []
    reranked_ids: list[str] = []

    class FakeExpander:
        def expand(self, query, results, top_k):
            graph_seed_inputs[:] = [r["chunk_id"] for r in results]
            return [*results, {"chunk_id": "graph-1", "origin": "graph"}], {"used": True}

    class FollowUpJointRetriever:
        retrieval_strategy = "reranker"

        async def retain_current_chunks(self, chunks):
            return chunks

        async def search_many(self, queries, **kwargs):
            return [
                [
                    {"chunk_id": "fresh-1", "text": "f1", "score": 0.8},
                    {"chunk_id": "fresh-2", "text": "f2", "score": 0.7},
                ]
            ]

        async def fetch_chunks(self, chunk_ids):
            return [{"chunk_id": cid, "text": "g1"} for cid in chunk_ids]

        async def rank_candidates(self, query, results):
            reranked_ids[:] = [r["chunk_id"] for r in results]
            return [{**r, "score": 0.9, "reranker_score": 0.9, "final_score": 0.9} for r in results]

        async def expand_neighbors(self, results):
            return results

    node = RetrievalNode(
        retriever=FollowUpJointRetriever(),  # type: ignore[arg-type]
        llm_provider=lambda: _RewriteLLM("aktif kuliah kembali baa"),
        follow_up_classifier=_FollowUpDecision(True),
        graph_expander=FakeExpander(),  # type: ignore[arg-type]
    )
    node.top_k = 1
    node.candidate_multiplier = 2  # fresh pool cap = 2

    state = _document_state("Kalau setelah itu dokumen ke BAA apa?")
    state.resolved_query = "masa cuti akademik"
    state.conversation_evidence = [
        {"chunk_id": "old-1", "text": "cuti 2 tahun", "final_score": 0.95},
        {"chunk_id": "old-2", "text": "biaya 5%", "final_score": 0.90},
    ]

    await node.run(state)

    assert graph_seed_inputs == ["fresh-1", "fresh-2"]
    assert reranked_ids == ["fresh-1", "fresh-2", "graph-1", "old-1", "old-2"]


async def test_unit_empty_reranked_seeds_skip_neighbor_scroll_and_cap_confidence() -> None:
    """Zero kept seeds skip expand_neighbors; stopword overlap never pushes confidence > 1.0."""
    expand_called = False

    class EmptyAfterRerankRetriever:
        retrieval_strategy = "reranker"

        async def retain_current_chunks(self, chunks):
            return chunks

        async def search_many(self, queries, **kwargs):
            return [[{"chunk_id": "c1", "text": "noisy", "score": 0.5}]]

        async def rank_candidates(self, query, results):
            return []

        async def expand_neighbors(self, results):
            nonlocal expand_called
            expand_called = True
            return results

    node = RetrievalNode(
        retriever=EmptyAfterRerankRetriever(),  # type: ignore[arg-type]
        llm_provider=lambda: None,
        graph_expander=None,
    )
    node.graph_expander = None
    update = await node.run(_document_state("tarif sewa helipad"))
    assert expand_called is False
    assert update["retrieved_chunks"] == []
    assert update["response_confidence"] == 0.0

    confidence, warning = node._score_retrieval_confidence(
        query="Berapa tarif sewa helipad di gedung rektorat untuk mahasiswa",
        results=[
            {
                "chunk_id": f"c{i}",
                "text": "Mahasiswa di gedung wajib hadir untuk kuliah.",
                "score": 0.39,
                "reranker_score": 0.39,
            }
            for i in range(5)
        ],
    )
    assert 0.0 <= confidence < 0.45
    assert warning is not None


async def test_unit_previous_evidence_carries_highest_seed_rank_despite_window_order() -> None:
    """Contiguous reading order in conversation_evidence does not demote top-ranked seeds."""
    retriever = _RankedRetriever(count=1)
    node = RetrievalNode(
        retriever=retriever,
        llm_provider=lambda: _RewriteLLM("syarat cuti akademik"),
        follow_up_classifier=_FollowUpDecision(True),
    )
    node._MAX_CARRIED_CHUNKS = 1  # type: ignore[misc]
    state = _document_state("kalau biayanya?")
    state.resolved_query = "cuti akademik"
    state.conversation_evidence = [
        {"chunk_id": "doc:0", "text": "intro", "final_score": 0.55, "seed_rank": 2},
        {"chunk_id": "doc:1", "text": "main rule", "final_score": 0.95, "seed_rank": 1},
    ]

    update = await node.run(state)

    assert update["retrieved_chunks"][0]["chunk_id"] == "doc:1"


async def test_unit_retrieval_jev_verdict_controls_pinning() -> None:
    """Jev can mark a question as a follow-up and keep the prior evidence."""
    retriever = _RankedRetriever(count=2)
    node = RetrievalNode(
        retriever=retriever,
        llm_provider=lambda: _RewriteLLM("syarat cuti akademik"),
        follow_up_classifier=_FollowUpDecision(True),
    )
    node.top_k = 4
    state = _document_state("Apa syarat semester lima?")
    state.conversation_evidence = [{"chunk_id": "old-1", "text": "old", "final_score": 0.8}]

    update = await node.run(state)

    assert update["retrieved_chunks"][0]["chunk_id"] == "old-1"
    assert update["retrieved_chunks"][0]["carried_forward"] is True


async def test_unit_retrieval_jev_verdict_controls_scope() -> None:
    """Jev can mark a question as a follow-up and keep the previous scope."""
    retriever = _RecordingRetriever()
    node = RetrievalNode(
        retriever=retriever,
        llm_provider=lambda: _RewriteLLM("syarat cuti"),
        follow_up_classifier=_FollowUpDecision(True),
    )
    state = _document_state("Apa syarat semester lima?")
    state.current_intent = "query_document"
    state.retrieval_scope = "transcript"

    await node.run(state)

    assert retriever.document_types == [None]


async def test_unit_retrieval_sends_history_to_follow_up_classifier() -> None:
    """Jev receives the conversation, not only the latest fragment."""
    classifier = _FollowUpDecision(None)
    node = RetrievalNode(
        retriever=_RecordingRetriever(),
        llm_provider=lambda: _RewriteLLM("syarat cuti akademik"),
        follow_up_classifier=classifier,
    )
    state = _document_state("kalau semester lima?")
    state.messages.append(HumanMessage(content="berapa syarat mata kuliah pilihan?"))
    state.messages.append(AIMessage(content="Minimal 24 SKS."))
    state.messages.append(HumanMessage(content="kalau semester lima?"))

    await node.run(state)

    question, history, session_id = classifier.calls[0]
    assert question == "kalau semester lima?"
    assert "berapa syarat mata kuliah pilihan?" in history
    assert "Minimal 24 SKS." in history
    assert session_id == "retrieval-test"


async def test_unit_retrieval_stores_resolved_query_and_scope() -> None:
    """The turn records the canonical query and scope for the next follow-up."""
    node, _, _ = _node("syarat cuti akademik")

    update = await node.run(_document_state("kalau yang tadi gimana?"))

    assert update["resolved_query"] == "syarat cuti akademik"
    assert update["retrieval_scope"] == "all"


async def test_unit_retrieval_corroborated_declarative_hits_avoid_false_warning() -> None:
    """Tight margins between two on-topic declarative chunks should not trigger a warning."""

    class _RerankerStub(_RecordingRetriever):
        retrieval_strategy = "reranker"

    node = RetrievalNode(
        retriever=_RerankerStub(),
        llm_provider=lambda: None,
        graph_expander=None,
    )
    node.graph_expander = None

    confidence, warning = node._score_retrieval_confidence(
        query="visi dan misi teknik informatika",
        results=[
            {
                "chunk_id": "kurikulum:9",
                "text": "Visi dan Misi Program Studi Teknik Informatika: unggul multiplatform.",
                "score": 0.26,
                "reranker_score": 0.26,
            },
            {
                "chunk_id": "panduan:37",
                "text": "VISI dan MISI Teknik Informatika dijiwai nilai Islam dan Sunda.",
                "score": 0.25,
                "reranker_score": 0.25,
            },
            {
                "chunk_id": "kemahasiswaan:1",
                "text": "Daftar isi bab identitas dan organisasi kemahasiswaan.",
                "score": 0.12,
                "reranker_score": 0.12,
            },
        ],
    )

    assert confidence >= 0.25
    assert warning is None


def test_unit_retrieval_confidence_counts_section_breadcrumb_overlap() -> None:
    """Topic terms carried in a section breadcrumb contribute to query overlap scoring."""

    class _RrfStub(_RecordingRetriever):
        retrieval_strategy = "rrf"

    node = RetrievalNode(
        retriever=_RrfStub(),
        llm_provider=lambda: None,
        graph_expander=None,
    )
    node.graph_expander = None

    confidence, warning = node._score_retrieval_confidence(
        query="tahap pendaftaran pembayaran dpp perwalian",
        results=[
            {
                "chunk_id": "panduan:111",
                "breadcrumb": (
                    "IV. ALUR PROSES STUDI > IV.1. Registrasi dan Perwalian > "
                    "IV.1.1. Tahap Pendaftaran dan Pembayaran DPP"
                ),
                "text": (
                    "Kegiatan ini dapat dilakukan setelah memenuhi kewajiban "
                    "administrasi uang kuliah tahun akademik berjalan."
                ),
                "score": 0.032,
                "rrf_score": 0.032,
            },
            {
                "chunk_id": "panduan:12",
                "text": "Kalender akademik ditetapkan setiap awal semester.",
                "score": 0.016,
                "rrf_score": 0.016,
            },
        ],
    )

    assert confidence >= 0.45
    assert warning is None


async def test_unit_retrieval_does_not_carry_evidence_when_switching_to_visi_misi() -> None:
    """Switching to visi dan misi does not pin unrelated prior-turn evidence."""
    retriever = _RankedRetriever(count=2)
    node = RetrievalNode(
        retriever=retriever,
        llm_provider=lambda: _RewriteLLM("visi dan misi teknik informatika"),
    )
    node.top_k = 4
    state = _document_state("kalau visi dan misinya?")
    state.conversation_evidence = [
        {"chunk_id": "old-1", "text": "aturan cuti akademik", "final_score": 0.8}
    ]

    update = await node.run(state)

    assert all("carried_forward" not in chunk for chunk in update["retrieved_chunks"])


def test_unit_structural_numeral_normalization_covers_academic_labels() -> None:
    """Arabic and Roman numerals normalize across structural labels, not just semester."""
    node, _, _ = _node("unused")

    assert node._expand_query("daftar mata kuliah Pilihan 2") == "daftar mata kuliah Pilihan II"
    assert node._expand_query("daftar mata kuliah Pilihan II") == "daftar mata kuliah Pilihan 2"
    assert node._expand_query("evaluasi tahap 1 bab 2") == "evaluasi tahap I bab II"


async def test_unit_drill_down_follow_up_strips_semester_and_skips_pinning() -> None:
    """Drilling into a table placeholder drops inherited semester noise and old table pinning."""
    searched_queries: list[list[str]] = []

    class _DrillDownRetriever(_RankedRetriever):
        async def search_many(
            self,
            queries: list[str],
            document_type: Any = None,
            top_k: int = 5,
            score_threshold: float = 0.2,
        ) -> list[list[dict]]:
            searched_queries.append(list(queries))
            return await super().search_many(queries, document_type, top_k, score_threshold)

    node = RetrievalNode(
        retriever=_DrillDownRetriever(count=2),
        llm_provider=lambda: _RewriteLLM(
            "Daftar mata kuliah Pilihan 2 Semester 6 Teknik Informatika"
        ),
        follow_up_classifier=_FollowUpDecision(None),
    )
    state = _document_state("apa saja yang ada di pilihan 2")
    state.resolved_query = "daftar mata kuliah Semester 6 Teknik Informatika"
    state.messages = [
        HumanMessage(content="apa aja matakuliah semester 6"),
        AIMessage(content="11. IF21P0XXX - Pilihan 2 (3 SKS)"),
        HumanMessage(content="apa saja yang ada di pilihan 2"),
    ]
    state.conversation_evidence = [
        {
            "chunk_id": "sem6-table",
            "filename": "Kurikulum.pdf",
            "text": "| 11 | IF21P0XXX | Pilihan 2 | 3 |",
            "final_score": 0.9,
        }
    ]

    update = await node.run(state)

    assert all("carried_forward" not in chunk for chunk in update["retrieved_chunks"])
    flat = searched_queries[0]
    assert any("Pilihan II" in q and "Semester" not in q for q in flat), flat


async def test_unit_retrieval_whitespace_query_skips_retain_current_chunks() -> None:
    """Whitespace-only queries exit before launching retain_current_chunks."""

    class _FailOnRetainRetriever(_RecordingRetriever):
        def __init__(self) -> None:
            super().__init__()
            self.retain_calls = 0

        async def retain_current_chunks(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
            self.retain_calls += 1
            return chunks

    retriever = _FailOnRetainRetriever()
    node = RetrievalNode(retriever=retriever, llm_provider=lambda: None)
    state = _document_state("   \n\t  ")
    state.conversation_evidence = [{"chunk_id": "old-1", "text": "old"}]

    update = await node.run(state)

    assert retriever.retain_calls == 0
    assert retriever.searched == []
    assert update["retrieved_chunks"] == []
    assert update["requires_retrieval"] is False
    assert update["response_confidence"] == 0.0
    assert update["retrieval_warning"] is not None


async def test_unit_retrieval_cancels_retain_task_on_empty_or_failed_queries(
    monkeypatch: Any,
) -> None:
    """In-flight retain_current_chunks task is cancelled cleanly when queries are empty or fail."""
    cancelled_events: list[bool] = []
    started = asyncio.Event()
    gate = asyncio.Event()

    class _BlockingRetainRetriever(_RecordingRetriever):
        async def retain_current_chunks(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
            started.set()
            try:
                await gate.wait()
            except asyncio.CancelledError:
                cancelled_events.append(True)
                raise
            return chunks

    node = RetrievalNode(retriever=_BlockingRetainRetriever(), llm_provider=lambda: None)
    state = _document_state("pertanyaan valid")
    state.conversation_evidence = [{"chunk_id": "old-1", "text": "old"}]

    async def empty_queries(*args: Any, **kwargs: Any) -> list[str]:
        await asyncio.wait_for(started.wait(), timeout=2.0)
        return []

    monkeypatch.setattr(node, "_build_queries", empty_queries)
    empty_update = await node.run(state)
    assert empty_update["retrieved_chunks"] == []
    assert empty_update["requires_retrieval"] is False
    assert cancelled_events == [True]

    cancelled_events.clear()
    started.clear()

    async def failing_queries(*args: Any, **kwargs: Any) -> list[str]:
        await asyncio.wait_for(started.wait(), timeout=2.0)
        raise RuntimeError("query prep failed")

    monkeypatch.setattr(node, "_build_queries", failing_queries)
    error_update = await node.run(state)
    assert "error" in error_update
    assert cancelled_events == [True]
