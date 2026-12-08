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

