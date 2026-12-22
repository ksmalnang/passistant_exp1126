"""Unit tests for bounded graph expansion and evidence merging."""

from __future__ import annotations

from types import SimpleNamespace

from src.graph.expand import GraphExpander


class _Store:
    def verify(self) -> None:
        return None

    def seed_entities(self, **kwargs):
        return [
            {
                "entity_id": "regulation:cuti",
                "name": "Cuti",
                "entity_type": "Regulation",
                "df": 3,
                "source": "query",
            }
        ]

    def expand_entities(self, **kwargs):
        return [
            {
                "entity_id": "requirement:biaya",
                "name": "Biaya administrasi",
                "entity_type": "Requirement",
                "df": 2,
                "rel": "REQUIRES",
                "hop": 1,
            }
        ]

    def chunks_for_entities(self, **kwargs):
        return [
            {
                "chunk_id": "kb:chunk:2",
                "text": "Biaya administrasi cuti sebesar 5% dari DPP.",
                "filename": "wadek.pdf",
                "page": 86,
                "document_id": "kb",
                "shared": 2,
                "entities": ["Cuti", "Biaya administrasi"],
            }
        ]


def _settings(**overrides):
    values = {
        "GRAPH_RAG_ROUTING": "always",
        "GRAPH_RAG_MAX_ENTITIES": 10,
        "GRAPH_RAG_MAX_ENTITY_FREQUENCY": 40,
        "GRAPH_RAG_MAX_HOPS": 1,
        "GRAPH_RAG_MAX_EXTRA_CHUNKS": 1,
        "GRAPH_RAG_SEED_CHUNKS": 3,
        "GRAPH_RAG_ALLOWED_RELATIONSHIPS": ["REQUIRES"],
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_expansion_preserves_all_candidates_and_marks_graph_origin() -> None:
    expander = GraphExpander(_Store(), _settings())
    seeds = [
        {"chunk_id": "kb:chunk:1", "text": "Cuti akademik.", "score": 0.9},
        {"chunk_id": "kb:chunk:3", "text": "Lain.", "score": 0.8},
    ]

    results, trace = expander.expand("syarat cuti", seeds, top_k=2)

    assert trace["used"] is True
    assert len(results) == 3
    assert results[0]["chunk_id"] == "kb:chunk:1"
    assert results[1]["chunk_id"] == "kb:chunk:3"
    assert results[2]["origin"] == "graph"
    assert results[2]["chunk_id"] == "kb:chunk:2"
    assert "score" not in results[2]


def test_expansion_uses_three_seeds_but_excludes_every_existing_candidate() -> None:
    class RecordingStore(_Store):
        def seed_entities(self, **kwargs):
            assert kwargs["seed_chunk_ids"] == ["c0", "c1", "c2"]
            return super().seed_entities(**kwargs)

        def chunks_for_entities(self, **kwargs):
            assert kwargs["exclude_chunk_ids"] == ["c0", "c1", "c2", "c3", "c4"]
            assert kwargs["limit"] == 4
            return super().chunks_for_entities(**kwargs)

    expander = GraphExpander(RecordingStore(), _settings(GRAPH_RAG_MAX_EXTRA_CHUNKS=4))
    results = [{"chunk_id": f"c{i}", "score": 1 - i / 10} for i in range(5)]
    expanded, _ = expander.expand("syarat cuti", results, top_k=1)
    assert expanded[:5] == results
    assert len(expanded) == 6


def test_expansion_falls_back_to_seeds_when_store_fails() -> None:
    class Broken(_Store):
        def seed_entities(self, **kwargs):
            raise RuntimeError("neo4j down")

    expander = GraphExpander(Broken(), _settings())
    seeds = [{"chunk_id": "kb:chunk:1", "text": "Cuti.", "score": 0.9}]

    results, trace = expander.expand("syarat cuti", seeds, top_k=5)

    assert results == seeds
    assert trace["used"] is False
    assert "neo4j down" in trace["error"]


def test_routing_skips_simple_lookup_in_multi_hop_mode() -> None:
    expander = GraphExpander(_Store(), _settings(GRAPH_RAG_ROUTING="multi_hop"))
    seeds = [{"chunk_id": "kb:chunk:1", "text": "Cuti.", "score": 0.9}]

    results, trace = expander.expand("berapa lama cuti", seeds, top_k=5)

    assert results == seeds
    assert trace["skipped"] == "routing"


def test_store_seed_entities_matches_aliases_with_word_boundaries() -> None:
    from unittest.mock import MagicMock

    from src.graph.store import GraphStore

    rows = [
        {
            "entity_id": "elective_group:pilihan_2",
            "name": "Pilihan 2",
            "entity_type": "ElectiveGroup",
            "normalized_name": "pilihan 2",
            "aliases": ["Pilihan II"],
            "df": 3,
        },
        {
            "entity_id": "elective_group:pilihan_3",
            "name": "Pilihan 3",
            "entity_type": "ElectiveGroup",
            "normalized_name": "pilihan 3",
            "aliases": ["Pilihan III"],
            "df": 3,
        },
    ]
    session = MagicMock()
    session.__enter__.return_value = session
    session.run.return_value = rows
    driver = MagicMock()
    driver.session.return_value = session

    store = object.__new__(GraphStore)
    store._driver = driver
    store.database = "neo4j"
    store.timeout_seconds = 5.0

    matched_roman = store.seed_entities(
        seed_chunk_ids=[],
        query="Apa saja mata kuliah di Kelompok Pilihan-II?",
        max_entities=5,
        max_frequency=40,
    )
    assert [item["entity_id"] for item in matched_roman] == ["elective_group:pilihan_2"]

    matched_three = store.seed_entities(
        seed_chunk_ids=[],
        query="Apa saja mata kuliah di Pilihan III?",
        max_entities=5,
        max_frequency=40,
    )
    assert [item["entity_id"] for item in matched_three] == ["elective_group:pilihan_3"]


def test_store_seed_entities_suppresses_subspan_and_allows_three_char_acronyms() -> None:
    from unittest.mock import MagicMock

    from src.graph.store import GraphStore

    rows = [
        {
            "entity_id": "course:IF21P4701",
            "name": "Proyek Data Science",
            "entity_type": "Course",
            "normalized_name": "proyek data science",
            "aliases": ["IF21P4701", "Proyek Data Science"],
            "df": 4,
        },
        {
            "entity_id": "course:IF21P3702",
            "name": "Data Science",
            "entity_type": "Course",
            "normalized_name": "data science",
            "aliases": ["IF21P3702", "Data Science"],
            "df": 4,
        },
        {
            "entity_id": "program:pwk",
            "name": "Perencanaan Wilayah dan Kota",
            "entity_type": "Program",
            "normalized_name": "perencanaan wilayah dan kota",
            "aliases": ["PWK"],
            "df": 5,
        },
        {
            "entity_id": "regulation:dan",
            "name": "dan",
            "entity_type": "Regulation",
            "normalized_name": "dan",
            "aliases": [],
            "df": 1,
        },
    ]
    session = MagicMock()
    session.__enter__.return_value = session
    session.run.return_value = rows
    driver = MagicMock()
    driver.session.return_value = session

    store = object.__new__(GraphStore)
    store._driver = driver
    store.database = "neo4j"
    store.timeout_seconds = 5.0

    matched = store.seed_entities(
        seed_chunk_ids=[],
        query="Proyek Data Science dan PWK",
        max_entities=10,
        max_frequency=40,
    )
    assert [item["entity_id"] for item in matched] == ["course:IF21P4701", "program:pwk"]

    both = store.seed_entities(
        seed_chunk_ids=[],
        query="Bandingkan Data Science dan Proyek Data Science",
        max_entities=10,
        max_frequency=40,
    )
    assert {item["entity_id"] for item in both} == {"course:IF21P4701", "course:IF21P3702"}


def test_expansion_weights_query_entities_higher_and_traverses_specific_query_seeds() -> None:
    recorded: dict[str, object] = {}

    class WeightedStore(_Store):
        def seed_entities(self, **kwargs):
            return [
                {
                    "entity_id": "course:IF21P4701",
                    "name": "Proyek Data Science",
                    "entity_type": "Course",
                    "df": 2,
                    "source": "query",
                },
                {
                    "entity_id": "semester:7",
                    "name": "Semester 7",
                    "entity_type": "Semester",
                    "df": 25,
                    "source": "query",
                },
                {
                    "entity_id": "course:unrelated",
                    "name": "Unrelated Course",
                    "entity_type": "Course",
                    "df": 3,
                    "source": "chunk",
                },
            ]

        def expand_entities(self, **kwargs):
            recorded["traversal_ids"] = kwargs["entity_ids"]
            return [
                {
                    "entity_id": "elective_group:pilihan_4",
                    "name": "Pilihan 4",
                    "entity_type": "ElectiveGroup",
                    "df": 10,
                    "rel": "PART_OF",
                    "hop": 1,
                    "confidence": 1.0,
                }
            ]

        def chunks_for_entities(self, **kwargs):
            recorded["weights"] = kwargs["entity_weights"]
            return [
                {
                    "chunk_id": "kb:chunk:9",
                    "filename": "kurikulum.pdf",
                    "page": 82,
                    "document_id": "kb",
                    "shared": 2,
                    "graph_score": 2.665,
                    "entities": ["Proyek Data Science", "Pilihan 4"],
                }
            ]

    expander = GraphExpander(WeightedStore(), _settings(GRAPH_RAG_MAX_EXTRA_CHUNKS=2))
    results, trace = expander.expand(
        "Proyek Data Science semester 7",
        [{"chunk_id": "kb:chunk:1", "score": 0.9}],
        top_k=5,
    )

    assert trace["used"] is True
    assert recorded["traversal_ids"] == ["course:IF21P4701"]
    weights = recorded["weights"]
    assert isinstance(weights, dict)
    assert weights["course:IF21P4701"] > weights["elective_group:pilihan_4"]
    assert weights["course:IF21P4701"] > weights["course:unrelated"]
    assert weights["elective_group:pilihan_4"] > weights["course:unrelated"]
    assert results[-1]["graph_score"] == 2.665
    assert "score" not in results[-1]
