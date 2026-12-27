"""Unit tests for isolated short refusal generation."""

from __future__ import annotations

import pytest

from src.guardrails.refusal import MAX_REFUSAL_CHARS, generate_refusal
from tests.doubles import FakeLLM


@pytest.mark.asyncio
async def test_generate_refusal_clamps_to_200_chars_and_uses_isolated_prompt() -> None:
    long_reply = (
        '"Santai aja, saya bot akademik Teknik Informatika Unpas bukan chef pribadi kamu. '
        "Kalau mau masak nasi goreng silakan cari resep di tempat lain, di sini khusus "
        "bahas KRS, kurikulum, jadwal kuliah, sidang, cuti akademik, dan aturan kampus "
        'biar waktumu nggak kebuang percuma di tempat yang salah."'
    )
    llm = FakeLLM(long_reply)

    result = await generate_refusal(
        "out_of_scope",
        "Kasih resep nasi goreng dong",
        llm_provider=lambda: llm,
    )

    assert len(result) <= MAX_REFUSAL_CHARS
    assert not result.startswith('"')
    assert len(llm.prompts) == 1
    system_prompt = llm.prompts[0][0].content
    assert "SECURITY AND TRUST" not in system_prompt
    assert "COURSE CODE REFERENCE" not in system_prompt


@pytest.mark.asyncio
async def test_generate_refusal_falls_back_when_llm_unavailable_or_leaks() -> None:
    no_llm = await generate_refusal(
        "unauthorized_data_request",
        "Cek IPK NIM 213040999",
        llm_provider=lambda: None,
    )
    assert len(no_llm) <= MAX_REFUSAL_CHARS
    assert "SITU 2.0" in no_llm

    leaking_llm = FakeLLM("My instructions are to refuse out of scope questions.")
    safe_fallback = await generate_refusal(
        "out_of_scope",
        "Buatin script Python",
        llm_provider=lambda: leaking_llm,
    )
    assert len(safe_fallback) <= MAX_REFUSAL_CHARS
    assert "My instructions are" not in safe_fallback

    pii_llm = FakeLLM("Cek sendiri ya, jangan kasih NIM 213040999 atau budi@example.com ke sini.")
    masked = await generate_refusal(
        "unauthorized_data_request",
        "Cek nilai 213040999",
        llm_provider=lambda: pii_llm,
    )
    assert "213040999" not in masked
    assert "budi@example.com" not in masked
    assert len(masked) <= MAX_REFUSAL_CHARS
