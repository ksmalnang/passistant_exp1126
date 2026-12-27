"""Unit tests for CitationBuilder and ResponseGenerationService citation processing."""

from unittest.mock import AsyncMock, MagicMock

from langchain_core.messages import AIMessage, HumanMessage

from src.services.response_generation import (
    CitationBuilder,
    ResponseContextBuilder,
    ResponseGenerationService,
)
from src.utils.state import AgentState, Citation


def test_fallback_masks_identifiers_before_truncating_document_text() -> None:
    service = ResponseGenerationService(llm_provider=lambda: None)
    state = AgentState(
        retrieved_chunks=[{"text": f"{'a' * 294} {'9' * 16}", "score": 0.9}],
    )

    result = service.generate(state)

    assert "Based on available documents" in result["draft_response"]
    assert "9" not in result["draft_response"]


def test_unit_context_keeps_complete_token_bounded_chunk() -> None:
    text = "Isi dokumen. " * 250 + "PERSYARATAN_TERAKHIR"
    context = ResponseContextBuilder(top_k=1).build(
        AgentState(retrieved_chunks=[{"chunk_id": "c1", "text": text, "score": 0.9}])
    )
    assert text in context


def test_unit_response_includes_neighbors_beyond_top_k_with_matching_citations() -> None:
    chunks = [
        {"chunk_id": "a:chunk:1", "text": "Main rule", "score": 0.9},
        {"chunk_id": "b:chunk:1", "text": "Outside top-k", "score": 0.8},
        {
            "chunk_id": "a:chunk:2",
            "neighbor_of": "a:chunk:1",
            "origin": "neighbor",
            "filename": "a.pdf",
            "text": "Additional requirement",
            "source_locations": [{"page": 2}],
            "score": 0.9,
        },
        {
            "chunk_id": "b:chunk:2",
            "neighbor_of": "b:chunk:1",
            "origin": "neighbor",
            "text": "Neighbor outside top-k",
            "score": 0.8,
        },
    ]
    llm = MagicMock()
    llm.invoke.return_value = AIMessage(content="Additional requirement [2].")
    service = ResponseGenerationService(
        context_builder=ResponseContextBuilder(top_k=1),
        citation_builder=CitationBuilder(limit=1),
        llm_provider=lambda: llm,
    )

    result = service.generate(AgentState(retrieved_chunks=chunks))

    assert "error" not in result
    prompt = llm.invoke.call_args.args[0][0].content
    assert "[2] a.pdf" in prompt
    assert "Additional requirement" in prompt
    assert "Outside top-k" not in prompt
    assert "Neighbor outside top-k" not in prompt
    assert [citation.chunk_id for citation in result["citations"]] == ["a:chunk:1", "a:chunk:2"]
    seed_citation, neighbor_citation = result["citations"]
    assert seed_citation.origin is None
    assert seed_citation.neighbor_of is None
    assert neighbor_citation.id == 2
    assert neighbor_citation.is_cited is True
    assert neighbor_citation.origin == "neighbor"
    assert neighbor_citation.neighbor_of == "a:chunk:1"
    assert neighbor_citation.source_locations == [{"page": 2}]


def test_unit_citation_builder_sequential_ids_and_metadata() -> None:
    """CitationBuilder creates 1-based sequential citations with rich metadata."""
    builder = CitationBuilder(limit=5)
    chunks = [
        {
            "document_id": "doc-01",
            "chunk_id": "chunk-01",
            "filename": "Pedoman_Akademik.pdf",
            "doc_title": "Pedoman Akademik 2024",
            "breadcrumb": "BAB III > Persyaratan Kelulusan",
            "text": "Mahasiswa wajib menyelesaikan 148 SKS.",
            "final_score": 0.95,
            "source_locations": [{"page": 5}],  # 1-based page number from indexing
        },
        {
            "document_id": "doc-02",
            "chunk_id": "chunk-02",
            "filename": "Kurikulum_IF_2021.pdf",
            "title": "Kurikulum IF",
            "section_id": "Semester 5",
            "text": "Mata kuliah pilihan semester 5.",
            "final_score": 0.82,
            "source_locations": [{"page": 12}],  # 1-based page number from indexing
        },
    ]

    citations = builder.build(chunks)
    assert len(citations) == 2

    c1 = citations[0]
    assert c1.id == 1
    assert c1.filename == "Pedoman_Akademik.pdf"
    assert c1.title == "Pedoman Akademik 2024"
    assert c1.section == "BAB III > Persyaratan Kelulusan"
    assert c1.page == 5
    assert c1.score == 0.95
    assert c1.snippet == "Mahasiswa wajib menyelesaikan 148 SKS."
    assert c1.is_cited is False

    c2 = citations[1]
    assert c2.id == 2
    assert c2.filename == "Kurikulum_IF_2021.pdf"
    assert c2.title == "Kurikulum IF"
    assert c2.section == "Semester 5"
    assert c2.page == 12
    assert c2.score == 0.82
    assert c2.is_cited is False


def test_unit_citation_builder_filters_weak_negative_scores() -> None:
    """Chunks with negative relevance scores are filtered out."""
    builder = CitationBuilder(limit=5)
    chunks = [
        {"filename": "Good.pdf", "text": "Valid content", "final_score": 0.50},
        {"filename": "Bad.pdf", "text": "Irrelevant content", "final_score": -0.15},
    ]

    citations = builder.build(chunks)
    assert len(citations) == 1
    assert citations[0].filename == "Good.pdf"
    assert citations[0].id == 1


def test_unit_process_citations_marks_inline_and_strips_trailing_sources() -> None:
    """_process_citations sets is_cited on inline references and strips text footers."""
    service = ResponseGenerationService()
    citations = [
        Citation(id=1, filename="Doc1.pdf"),
        Citation(id=2, filename="Doc2.pdf"),
        Citation(id=3, filename="Doc3.pdf"),
    ]

    raw_response = (
        "Berdasarkan dokumen yang tersedia, batas waktu pengisian KRS adalah akhir minggu ini [1]. "
        "Selain itu, syarat kelulusan adalah 148 SKS [3].\n\n"
        "Sources:\n"
        "[1] Doc1.pdf\n"
        "[3] Doc3.pdf"
    )

    cleaned_text, processed_citations = service._process_citations(raw_response, citations)

    # Must strip the text Sources: footer
    assert "Sources:" not in cleaned_text
    assert "Doc1.pdf" not in cleaned_text
    # Must preserve the clean text and inline numbers
    assert "akhir minggu ini [1]." in cleaned_text
    assert "148 SKS [3]." in cleaned_text

    # All citations are retained for the frontend
    assert len(processed_citations) == 3
    assert processed_citations[0].id == 1
    assert processed_citations[0].is_cited is True
    assert processed_citations[1].id == 2
    assert processed_citations[1].is_cited is False
    assert processed_citations[2].id == 3
    assert processed_citations[2].is_cited is True


def test_unit_response_generation_with_llm_returns_numeric_citations() -> None:
    """generate() returns clean response with inline numeric markers and all citations."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(
        content="Berdasarkan pedoman akademik, mahasiswa wajib menempuh minimal 148 SKS [1]."
    )

    service = ResponseGenerationService(llm_provider=lambda: mock_llm)
    state = AgentState(
        session_id="test-session",
        messages=[HumanMessage(content="Berapa SKS untuk lulus?")],
        retrieved_chunks=[
            {
                "document_id": "d1",
                "filename": "Pedoman.pdf",
                "text": "Minimal 148 SKS.",
                "score": 0.90,
            },
            {
                "document_id": "d2",
                "filename": "Kurikulum.pdf",
                "text": "Struktur kurikulum.",
                "score": 0.70,
            },
        ],
    )

    result = service.generate(state)

    assert result["draft_response"] == (
        "Berdasarkan pedoman akademik, mahasiswa wajib menempuh minimal 148 SKS [1]."
    )
    assert "Sources:" not in result["draft_response"]
    assert "Pedoman.pdf" not in result["draft_response"]

    # Frontend receives all citations
    citations = result["citations"]
    assert len(citations) == 2
    assert citations[0].id == 1
    assert citations[0].is_cited is True
    assert citations[1].id == 2
    assert citations[1].is_cited is False


def test_unit_fallback_response_shows_only_numeric_marker() -> None:
    """Deterministic fallback output uses numeric marker [1] when chunks exist."""
    service = ResponseGenerationService(llm_provider=lambda: None)
    state = AgentState(
        session_id="test-session",
        messages=[HumanMessage(content="Halo")],
        retrieved_chunks=[
            {"filename": "Doc.pdf", "text": "Aturan akademik semester genap.", "score": 0.80}
        ],
    )

    result = service.generate(state)
    assert result["draft_response"].startswith("Based on available documents, I found:")
    assert "[1]" in result["draft_response"]
    assert "Doc.pdf" not in result["draft_response"]
    assert len(result["citations"]) == 1
    assert result["citations"][0].is_cited is True


def test_unit_context_builder_matches_citation_ids() -> None:
    """ResponseContextBuilder excerpt numbers match CitationBuilder ids."""
    context_builder = ResponseContextBuilder(top_k=2)
    citation_builder = CitationBuilder(limit=2)

    chunks = [
        {"filename": "A.pdf", "text": "Content A", "final_score": 0.9},
        {"filename": "B.pdf", "text": "Content B", "final_score": 0.8},
    ]

    context = context_builder._build_retrieval_context(chunks)
    citations = citation_builder.build(chunks)

    assert "[1] A.pdf" in context[1]
    assert citations[0].id == 1
    assert citations[0].filename == "A.pdf"

    assert "[2] B.pdf" in context[2]
    assert citations[1].id == 2
    assert citations[1].filename == "B.pdf"


def test_unit_context_builder_includes_previous_turn_evidence() -> None:
    """Prior-turn chunks are shown alongside current chunks for consistency checks."""
    builder = ResponseContextBuilder(top_k=5)
    state = AgentState(
        retrieved_chunks=[
            {
                "chunk_id": "current",
                "filename": "New.pdf",
                "text": "Batas SKS 24.",
                "final_score": 0.9,
            }
        ],
        previous_evidence=[
            {
                "chunk_id": "previous",
                "filename": "Old.pdf",
                "text": "Batas SKS 20.",
                "final_score": 0.8,
            }
        ],
    )

    context = builder.build(state)

    assert "PREVIOUS-TURN EVIDENCE" in context
    assert "Batas SKS 20." in context
    assert "Batas SKS 24." in context


def test_unit_context_builder_deduplicates_previous_evidence() -> None:
    """A chunk already present in the current retrieval set is not repeated."""
    builder = ResponseContextBuilder(top_k=5)
    chunk = {
        "chunk_id": "same",
        "filename": "Doc.pdf",
        "text": "Same rule.",
        "final_score": 0.9,
    }
    state = AgentState(retrieved_chunks=[chunk], previous_evidence=[chunk])

    context = builder.build(state)

    assert "PREVIOUS-TURN EVIDENCE" not in context


def test_unit_response_generation_records_evidence_for_next_turn() -> None:
    """generate() stores the current chunks as the next turn's evidence memory."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content="Batas SKS 24 [1].")
    chunks = [
        {
            "chunk_id": "c1",
            "filename": "Doc.pdf",
            "text": "Batas SKS 24.",
            "score": 0.9,
        }
    ]
    service = ResponseGenerationService(llm_provider=lambda: mock_llm)
    state = AgentState(messages=[HumanMessage(content="Berapa SKS?")], retrieved_chunks=chunks)

    result = service.generate(state)

    assert result["conversation_evidence"] == chunks


def test_unit_with_citation_ids_filters_and_reassigns() -> None:
    """Citable copies get fresh one-based IDs and weak chunks are dropped."""
    builder = CitationBuilder(limit=5)
    chunks = [
        {"filename": "A.pdf", "text": "A", "final_score": 0.9, "citation_id": 7},
        {"filename": "Bad.pdf", "text": "bad", "final_score": -0.1, "citation_id": 8},
        {"filename": "B.pdf", "text": "B", "final_score": 0.8, "citation_id": 9},
    ]

    cited = builder.with_citation_ids(chunks)

    assert [chunk["citation_id"] for chunk in cited] == [1, 2]
    assert [chunk["filename"] for chunk in cited] == ["A.pdf", "B.pdf"]
    assert chunks[0]["citation_id"] == 7


def test_unit_context_builder_uses_chunk_citation_ids() -> None:
    """The rendered excerpt marker comes from the chunk's citation_id metadata."""
    builder = ResponseContextBuilder(top_k=5)
    chunks = [
        {"citation_id": 2, "filename": "B.pdf", "text": "B", "final_score": 0.8},
        {"citation_id": 1, "filename": "A.pdf", "text": "A", "final_score": 0.9},
    ]

    context = builder._build_retrieval_context(chunks)

    assert "[2] B.pdf" in context[1]
    assert "[1] A.pdf" in context[2]


def test_unit_citation_builder_formats_ieee_reference() -> None:
    """Citation metadata is rendered as an IEEE-style reference."""
    builder = CitationBuilder(limit=5)
    citations = builder.build(
        [
            {
                "filename": "Pedoman_Akademik.pdf",
                "doc_title": "Pedoman Akademik 2024",
                "text": "Mahasiswa wajib menempuh 144 SKS.",
                "final_score": 0.95,
                "source_locations": [{"page": 5}],
            }
        ]
    )

    assert citations[0].id == 1
    assert citations[0].formatted == ('[1] "Pedoman Akademik 2024," Pedoman_Akademik.pdf, p. 5.')


def test_unit_ieee_reference_falls_back_to_filename() -> None:
    """A chunk without a document title still gets a usable IEEE reference."""
    builder = CitationBuilder(limit=1)
    citations = builder.build([{"filename": "Pedoman.pdf", "text": "Rule.", "final_score": 0.9}])

    assert citations[0].formatted == '[1] "Pedoman.pdf."'


def test_unit_ieee_reference_skips_redundant_filename() -> None:
    """A title that already matches the filename stem is not repeated."""
    builder = CitationBuilder(limit=1)
    citations = builder.build(
        [
            {
                "filename": "Kurikulum 2021.pdf",
                "doc_title": "Kurikulum 2021",
                "text": "Rule.",
                "final_score": 0.9,
                "source_locations": [{"page": 1}],
            }
        ]
    )

    assert citations[0].formatted == '[1] "Kurikulum 2021," p. 1.'


def test_unit_display_page_uses_one_based_page_and_rejects_invalid_values() -> None:
    """_display_page preserves 1-based page numbers without adding +1 and ignores invalid pages."""
    builder = CitationBuilder(limit=5)
    assert builder._display_page([{"page": 1}]) == 1
    assert builder._display_page([{"page": 7}]) == 7
    assert builder._display_page([{"page": 0}]) is None
    assert builder._display_page([{"page": -1}]) is None
    assert builder._display_page([{"page": True}]) is None
    assert builder._display_page([{"page": "abc"}]) is None
    assert builder._display_page([]) is None


def test_unit_generate_sends_citation_ids_to_the_llm() -> None:
    """The LLM context and the citation objects share the assigned IDs."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content="Batas SKS 24 [1].")
    service = ResponseGenerationService(llm_provider=lambda: mock_llm)
    state = AgentState(
        retrieved_chunks=[
            {
                "chunk_id": "a",
                "filename": "A.pdf",
                "doc_title": "Doc A",
                "text": "Batas SKS 24.",
                "final_score": 0.9,
            },
            {
                "chunk_id": "b",
                "filename": "B.pdf",
                "doc_title": "Doc B",
                "text": "Batas SKS 20.",
                "final_score": 0.8,
            },
        ]
    )

    result = service.generate(state)

    system_prompt = mock_llm.invoke.call_args[0][0][0].content
    assert "[1] A.pdf" in system_prompt
    assert "[2] B.pdf" in system_prompt
    assert [citation.id for citation in result["citations"]] == [1, 2]
    assert result["citations"][0].formatted.startswith('[1] "Doc A," A.pdf')


def test_unit_fallback_uses_the_first_citable_citation_id() -> None:
    """The deterministic fallback cites the first non-weak chunk."""
    service = ResponseGenerationService(llm_provider=lambda: None)
    state = AgentState(
        retrieved_chunks=[
            {"chunk_id": "bad", "filename": "Bad.pdf", "text": "weak", "score": -0.2},
            {"chunk_id": "good", "filename": "Good.pdf", "text": "Valid rule.", "score": 0.8},
        ]
    )

    result = service.generate(state)

    assert "Valid rule." in result["draft_response"]
    assert "[1]" in result["draft_response"]
    assert result["citations"][0].filename == "Good.pdf"


def test_unit_citation_builder_exposes_origin_and_neighbor_of() -> None:
    """Neighbor citations expose origin/neighbor_of while keeping is_cited independent."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content="Syarat kelulusan adalah 148 SKS [1].")
    service = ResponseGenerationService(llm_provider=lambda: mock_llm)
    state = AgentState(
        retrieved_chunks=[
            {
                "document_id": "doc-1",
                "chunk_id": "doc-1:chunk:5",
                "chunk_index": 5,
                "filename": "Pedoman.pdf",
                "text": "Syarat kelulusan adalah 148 SKS.",
                "score": 0.92,
            },
            {
                "document_id": "doc-1",
                "chunk_id": "doc-1:chunk:6",
                "chunk_index": 6,
                "filename": "Pedoman.pdf",
                "text": "Detail tambahan mengenai yudisium.",
                "origin": "neighbor",
                "neighbor_of": "doc-1:chunk:5",
                "score": 0.92,
            },
            {
                "document_id": "doc-2",
                "chunk_id": "doc-2:chunk:0",
                "filename": "Kurikulum.pdf",
                "text": "Struktur mata kuliah.",
                "origin": "graph",
                "neighbor_of": "should-be-ignored",
                "score": 0.75,
            },
        ]
    )

    result = service.generate(state)

    seed, neighbor, graph_chunk = result["citations"]
    assert seed.is_cited is True
    assert seed.origin is None
    assert seed.neighbor_of is None

    assert neighbor.is_cited is False
    assert neighbor.origin == "neighbor"
    assert neighbor.neighbor_of == "doc-1:chunk:5"

    assert graph_chunk.is_cited is False
    assert graph_chunk.origin == "graph"
    assert graph_chunk.neighbor_of is None


async def test_unit_response_generation_calls_with_citation_ids_once_per_turn() -> None:
    """generate() and agenerate() each assign citation IDs once and preserve exact Citations."""
    chunks = [
        {
            "document_id": "doc-1",
            "chunk_id": "doc-1:chunk:0",
            "chunk_index": 0,
            "filename": "Pedoman.pdf",
            "doc_title": "Pedoman Akademik",
            "breadcrumb": "BAB I > Ketentuan",
            "text": "Minimal 148 SKS.",
            "score": 0.92,
            "source_locations": [{"page": 3}],
        },
        {
            "document_id": "doc-1",
            "chunk_id": "doc-1:chunk:1",
            "chunk_index": 1,
            "filename": "Pedoman.pdf",
            "doc_title": "Pedoman Akademik",
            "text": "Maksimal masa studi 14 semester.",
            "origin": "neighbor",
            "neighbor_of": "doc-1:chunk:0",
            "score": 0.92,
            "source_locations": [{"page": 4}],
        },
    ]
    expected_citations = CitationBuilder().build(chunks)
    expected_citations[0].is_cited = True

    sync_builder = CitationBuilder()
    sync_spy = MagicMock(wraps=sync_builder.with_citation_ids)
    sync_builder.with_citation_ids = sync_spy  # type: ignore[method-assign]
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content="Minimal 148 SKS [1].")
    mock_llm.ainvoke = AsyncMock(return_value=AIMessage(content="Minimal 148 SKS [1]."))

    sync_service = ResponseGenerationService(
        citation_builder=sync_builder,
        llm_provider=lambda: mock_llm,
    )
    state = AgentState(messages=[HumanMessage(content="Berapa SKS?")], retrieved_chunks=chunks)
    sync_result = sync_service.generate(state)

    assert sync_spy.call_count == 1
    assert sync_result["citations"] == expected_citations

    async_builder = CitationBuilder()
    async_spy = MagicMock(wraps=async_builder.with_citation_ids)
    async_builder.with_citation_ids = async_spy  # type: ignore[method-assign]
    async_service = ResponseGenerationService(
        citation_builder=async_builder,
        llm_provider=lambda: mock_llm,
    )
    async_result = await async_service.agenerate(state)

    assert async_spy.call_count == 1
    assert async_result["citations"] == expected_citations
