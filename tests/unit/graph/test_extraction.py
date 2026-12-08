"""Unit tests for source-grounded graph extraction."""

from __future__ import annotations

from src.graph.extraction import (
    _semester_from_code,
    extract_deterministic,
    merge_extractions,
    normalize_name,
)


def test_deterministic_extraction_links_course_to_semester_and_program() -> None:
    chunk = {
        "chunk_id": "c1",
        "text": "| 3 | IF21W0803 | Keamanan Informasi | 2 |  |  | 2 |",
    }

    entities, relationships = extract_deterministic(chunk)

    courses = [entity for entity in entities if entity["entity_type"] == "Course"]
    semesters = [entity for entity in entities if entity["entity_type"] == "Semester"]
    assert courses[0]["entity_id"] == "course:IF21W0803"
    assert courses[0]["name"] == "Keamanan Informasi"
    assert courses[0]["normalized_name"] == normalize_name("Keamanan Informasi")
    assert semesters[0]["name"] == "Semester 8"
    assert {relationship["type"] for relationship in relationships} == {"OFFERED_IN", "PART_OF"}


def test_semester_from_code_handles_elective_codes() -> None:
    assert _semester_from_code("IF21W0503") == 5
    assert _semester_from_code("IF21P1502") == 5
    assert _semester_from_code("IF21P3702") == 7
    assert _semester_from_code("not-a-code") is None


def test_merge_extraction_deduplicates_entities_and_edges() -> None:
    first = [
        {
            "entity_id": "regulation:cuti",
            "name": "Cuti",
            "entity_type": "Regulation",
            "normalized_name": "cuti",
            "aliases": ["cuti akademik"],
            "confidence": 0.8,
        }
    ]
    second = [
        {
            "entity_id": "regulation:cuti",
            "name": "Cuti",
            "entity_type": "Regulation",
            "normalized_name": "cuti",
            "aliases": ["izin cuti"],
            "confidence": 0.9,
        }
    ]
    edge = {
        "source": "regulation:cuti",
        "type": "HAS_DEADLINE",
        "target": "deadline:30-september",
        "evidence": "30 September",
        "confidence": 1.0,
    }

    entities, relationships = merge_extractions([first, second], [[edge], [edge]])

    assert len(entities) == 1
    assert entities[0]["aliases"] == ["cuti akademik", "izin cuti"]
    assert entities[0]["confidence"] == 0.9
    assert len(relationships) == 1


def test_elective_group_normalizes_numerals_and_avoids_compulsory_pollution() -> None:
    compulsory_chunk = {
        "chunk_id": "sem6",
        "text": (
            "| 1 | IF21W0601 | Pemrograman Game | 2 |\n"
            "| 11 | IF21P0XXX | Pilihan 2 | 3 |"
        ),
    }
    _, comp_rels = extract_deterministic(compulsory_chunk)
    assert (
        "course:IF21W0601",
        "PART_OF",
        "electivegroup:pilihan-2",
    ) not in {(r["source"], r["type"], r["target"]) for r in comp_rels}

    roman_elective_chunk = {
        "chunk_id": "pil2-roman",
        "text": (
            "## Kelompok Pilihan II\n"
            "| Kode | Nama Mata Kuliah |\n"
            "| IF21P2603 | Big Data |"
        ),
    }
    entities, rels = extract_deterministic(roman_elective_chunk)
    groups = [e for e in entities if e["entity_type"] == "ElectiveGroup"]
    assert [g["entity_id"] for g in groups] == ["electivegroup:pilihan-2"]
    assert "Pilihan II" in groups[0]["aliases"]
    rel_set = {(r["source"], r["type"], r["target"]) for r in rels}
    assert ("course:IF21P2603", "PART_OF", "electivegroup:pilihan-2") in rel_set
    assert ("course:IF21P2603", "OFFERED_IN", "semester:semester-6") in rel_set

    wadek_elective_chunk = {
        "chunk_id": "pil2-wadek",
        "text": "| 2 | IF2120602 | Big Data | MKPBK | 3 |",
    }
    w_entities, w_rels = extract_deterministic(wadek_elective_chunk)
    w_courses = [e for e in w_entities if e["entity_type"] == "Course"]
    assert len(w_courses) == 1
    w_rel_set = {(r["source"], r["type"], r["target"]) for r in w_rels}
    assert (w_courses[0]["entity_id"], "PART_OF", "electivegroup:pilihan-2") in w_rel_set
    assert (w_courses[0]["entity_id"], "OFFERED_IN", "semester:semester-6") in w_rel_set
