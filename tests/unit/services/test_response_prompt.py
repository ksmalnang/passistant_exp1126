"""Unit tests for the response and query rewrite prompts."""

from src.utils.nodes.prompts import QUERY_REWRITE_PROMPT, RESPONSE_SYSTEM_PROMPT


def test_response_prompt_renders_and_documents_course_codes() -> None:
    """The prompt stays a valid context template and carries the code reference."""
    rendered = RESPONSE_SYSTEM_PROMPT.format(context="CTX")

    assert "CTX" in rendered
    assert "IF21W0103" in rendered
    assert "IF2100307" in rendered
    assert "IF21W0307" in rendered
    assert "elective" in rendered.lower()
    assert "Cross-turn consistency" in rendered
    assert "Previous-turn evidence" in rendered
    assert "citation ID" in rendered
    assert "Answer ONLY what the user actually asked" in rendered
    assert "adjacent context - continuation only" in rendered


def test_query_rewrite_prompt_renders_and_anchors_ft_unpas_abbreviations() -> None:
    """The rewrite prompt defines FT Unpas abbreviations like PRS and forbids guessing others."""
    rendered = QUERY_REWRITE_PROMPT.format(history="(no prior turns)", question="Apa aturan PRS?")

    assert "Apa aturan PRS?" in rendered
    assert "PRS = Perubahan Rencana Studi" in rendered
    assert "Never guess or invent an expansion" in rendered
