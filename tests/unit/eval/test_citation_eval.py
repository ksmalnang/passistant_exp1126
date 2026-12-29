"""Unit and offline integration tests for citation quality evaluation."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

import src.eval  # noqa: F401
from src.eval.citation_eval import (
    EntailmentJudgment,
    EntailmentRequest,
    OpenRouterCitationVerifier,
    aggregate_citation_audits,
    evaluate_response_citations,
    extract_citation_ids,
    score_citation_validity,
    segment_response_statements,
)
from src.eval.cli import _passthrough_args, parse_args
from src.eval.compare import build_comparison
from src.eval.dataset import write_dataset
from src.eval.evaluate import resolve_metrics, run_evaluation
from src.eval.models import DatasetSample, EvaluationConfig, OpenRouterSettings, SampleResult
from src.eval.multiturn.compare import build_multiturn_comparison
from src.eval.multiturn.dataset import write_multiturn_dataset
from src.eval.multiturn.evaluate import run_multiturn_evaluation
from src.eval.multiturn.models import (
    ConversationSample,
    MultiTurnEvaluationConfig,
    TurnSample,
    resolve_multiturn_metrics,
)
from src.eval.openrouter import InsufficientCreditsError


class _FakeVerifier:
    """Deterministic test verifier backed by a predicate over (passage_ids, statement)."""

    def __init__(
        self,
        judge_fn: Callable[[tuple[int, ...], str], EntailmentJudgment],
    ) -> None:
        self._judge_fn = judge_fn
        self.batch_calls: list[list[EntailmentRequest]] = []

    async def verify_batch(
        self,
        contexts: Sequence[str],
        requests: Sequence[EntailmentRequest],
    ) -> dict[str, EntailmentJudgment]:
        del contexts
        self.batch_calls.append(list(requests))
        return {req.check_id: self._judge_fn(req.passage_ids, req.statement) for req in requests}


def test_extract_citation_ids_handles_formats_and_ignores_non_citations() -> None:
    text = (
        "Syaratnya 138 SKS [1][2] dan lihat [1, 3] serta [panduan](https://example.com) "
        "atau [1](https://ignored.example) di [BAB IV].\n\nSumber:\n[9] Dokumen A"
    )
    assert extract_citation_ids(text) == [1, 2, 1, 3]


def test_segment_response_statements_indonesian_prose_and_abbreviations() -> None:
    text = (
        "Ajukan melalui SITU 2.0 paling lambat 1 Juli s.d. 30 September No. 12 [1]. "
        "**Wakil Dekan I** menandatangani surat tersebut. "
        "**Untuk UAS**, syarat minimal IPK 3.0. Mahasiswa wajib hadir 75%. [2]"
    )
    spans = segment_response_statements(text)
    assert [s.citation_ids for s in spans] == [(1,), (), (), (2,)]
    assert "SITU 2.0" in spans[0].text and "s.d." in spans[0].text
    assert spans[1].text == "Wakil Dekan I menandatangani surat tersebut."
    assert spans[2].text == "Untuk UAS, syarat minimal IPK 3.0."
    assert spans[3].text == "Mahasiswa wajib hadir 75%."


def test_segment_response_statements_groups_passistant_bullet_list() -> None:
    response = (
        "Saat mengajukan cuti akademik, lampiran yang perlu disiapkan antara lain:\n\n"
        "- Surat permohonan cuti akademik\n"
        "- Transkrip akademik\n"
        "- Bukti lunas DPP tahun sebelumnya [2]"
    )
    spans = segment_response_statements(response)
    assert len(spans) == 1
    assert spans[0].citation_ids == (2,)
    assert "Surat permohonan cuti akademik" in spans[0].text
    assert "Bukti lunas DPP tahun sebelumnya" in spans[0].text


def test_segment_response_statements_splits_individually_cited_bullets_and_tables() -> None:
    bullets = "Ketentuan ujian:\n\n- UTS minimal DPP 50% [1]\n- UAS minimal DPP 100% [2]"
    b_spans = segment_response_statements(bullets)
    assert len(b_spans) == 2
    assert [s.citation_ids for s in b_spans] == [(1,), (2,)]

    table = (
        "Daftar mata kuliah:\n\n"
        "| Kode | Nama | SKS |\n"
        "| --- | --- | --- |\n"
        "| IF21W0101 | Algoritma | 3 [1] |\n"
        "| IF21W0102 | Basis Data | 3 [2] |"
    )
    t_spans = segment_response_statements(table)
    assert len(t_spans) == 2
    assert [s.citation_ids for s in t_spans] == [(1,), (2,)]
    assert "Kode: IF21W0101" in t_spans[0].text


def test_score_citation_validity_edge_cases() -> None:
    assert score_citation_validity("Jawaban [1] dan [2].", ["a", "b"]).score == 1.0
    mixed = score_citation_validity("Jawaban [1], [0], dan [9].", ["a", "b", "c"])
    assert mixed.score == round(1 / 3, 4)
    assert mixed.invalid_markers == (0, 9)

    clean_empty = score_citation_validity("Informasi tidak ditemukan.", [])
    assert clean_empty.score == 1.0 and clean_empty.empty_context_clean is True

    bad_empty = score_citation_validity("Informasi tidak ditemukan [1].", [])
    assert bad_empty.score == 0.0 and bad_empty.empty_context_hallucinated is True

    abstain = score_citation_validity("Data tidak tersedia.", ["ctx"], answerable=False)
    assert abstain.score == 1.0

    missing = score_citation_validity("Syaratnya 138 SKS.", ["ctx"], answerable=True)
    assert missing.score is None and missing.skip_reason == "No citations in response"


async def test_qian_lenient_recall_vs_alce_strict_recall() -> None:
    # Statement 1 is grounded in [1]; statement 2 is uncited Course Code Reference (not in C_all).
    response = (
        "Syarat sidang skripsi minimal 138 SKS [1]. "
        "Kode IF21W0103 menunjukkan mata kuliah wajib semester 1."
    )
    contexts = ["Syarat sidang skripsi adalah lulus minimal 138 SKS."]

    def judge(pids: tuple[int, ...], stmt: str) -> EntailmentJudgment:
        if "138 SKS" in stmt and 1 in pids:
            return EntailmentJudgment("supported", "Stated in passage 1")
        return EntailmentJudgment("unsupported", "Not in context")

    verifier = _FakeVerifier(judge)
    outcome = await evaluate_response_citations(response, contexts, verifier)

    assert len(verifier.batch_calls) == 1
    assert outcome.scores["citation_recall"] == 1.0
    assert outcome.scores["alce_citation_recall"] == 0.5
    assert outcome.scores["citation_precision"] == 1.0
    assert outcome.scores["alce_citation_precision"] == 1.0
    assert outcome.scores["citation_f1"] == 1.0
    assert outcome.audit["counts"]["qian_excluded_statements"] == 1
    assert outcome.audit["statements"][1]["excluded_from_qian_recall"] is True


async def test_qian_comprehensive_precision_vs_alce_strict_on_duplicate_and_junk() -> None:
    # c1=A, c2=A, c3=B, c4=junk, statement=A and B.
    # ALCE punishes c1 and c2 because removing either leaves {c2,c3} or {c1,c3} supporting A∧B.
    # Qian Eq. (1)(b) credits c1, c2, c3 while still rejecting junk c4!
    response = "Mahasiswa harus memenuhi syarat A dan syarat B [1][2][3][4]."
    contexts = ["Syarat A berlaku.", "Syarat A juga ditulis di sini.", "Syarat B berlaku.", "Junk."]

    def judge(pids: tuple[int, ...], _stmt: str) -> EntailmentJudgment:
        has_a = (1 in pids) or (2 in pids)
        has_b = 3 in pids
        if has_a and has_b:
            return EntailmentJudgment("supported", "Covers A and B")
        return EntailmentJudgment("unsupported", "Missing part")

    verifier = _FakeVerifier(judge)
    outcome = await evaluate_response_citations(response, contexts, verifier)

    assert outcome.scores["citation_recall"] == 1.0
    assert outcome.scores["alce_citation_recall"] == 1.0
    assert outcome.scores["citation_precision"] == 0.75
    assert outcome.scores["alce_citation_precision"] == 0.25
    by_id = {entry["id"]: entry for entry in outcome.audit["statements"][0]["citations"]}
    assert (by_id[1]["relevant_qian"], by_id[1]["relevant_alce"]) == (1, 0)
    assert (by_id[2]["relevant_qian"], by_id[2]["relevant_alce"]) == (1, 0)
    assert (by_id[3]["relevant_qian"], by_id[3]["relevant_alce"]) == (1, 1)
    assert (by_id[4]["relevant_qian"], by_id[4]["relevant_alce"]) == (0, 0)


async def test_lazy_verifier_uses_single_batch_for_up_to_two_citations() -> None:
    response = "Syarat UTS 50% dan UAS 100% [1][2]."
    contexts = ["UTS 50%.", "UAS 100%."]

    def judge(pids: tuple[int, ...], _stmt: str) -> EntailmentJudgment:
        if set(pids) == {1, 2}:
            return EntailmentJudgment("supported", "Combined")
        return EntailmentJudgment("unsupported", "Partial")

    verifier = _FakeVerifier(judge)
    outcome = await evaluate_response_citations(response, contexts, verifier)

    assert len(verifier.batch_calls) == 1
    assert outcome.scores["citation_precision"] == 1.0
    assert outcome.scores["alce_citation_precision"] == 1.0


async def test_contradiction_verdict_and_micro_aggregation() -> None:
    def judge(_pids: tuple[int, ...], stmt: str) -> EntailmentJudgment:
        if "200 SKS" in stmt:
            return EntailmentJudgment("contradicted", "Passage says 144 SKS")
        return EntailmentJudgment("supported", "Exact match")

    verifier = _FakeVerifier(judge)
    out1 = await evaluate_response_citations(
        "Total lulus 200 SKS [1].", ["Total 144 SKS."], verifier
    )
    out2 = await evaluate_response_citations(
        "Cuti minimal 1 tahun [1]. Jadwal 1 Juli [1].",
        ["Cuti minimal 1 tahun dan jadwal 1 Juli."],
        verifier,
    )
    summary = aggregate_citation_audits([out1.audit, out2.audit])

    assert out1.scores["citation_recall"] == 0.0
    assert out1.scores["citation_precision"] == 0.0
    assert summary["qian_micro"]["recall"] == round(2 / 3, 4)
    assert summary["qian_micro"]["precision"] == round(2 / 3, 4)
    assert summary["verdict_distribution"]["statement_level"]["contradicted"] == 1
    assert summary["verdict_distribution"]["statement_level"]["contradiction_rate"] == round(
        1 / 3, 4
    )


async def test_openrouter_citation_verifier_parses_retries_and_propagates_credits() -> None:
    class _StubClient:
        def __init__(self, responses: list[Any]) -> None:
            self._responses = list(responses)
            self.calls = 0

        def chat(self, **_: Any) -> str:
            self.calls += 1
            nxt = self._responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

    client = _StubClient(
        [
            '{"checks": []}',  # Missing expected check_id -> triggers retry
            '```json\n{"checks": [{"id": "s1_p1", "verdict": "supported", "reason": "ok"}]}\n```',
        ]
    )
    verifier = OpenRouterCitationVerifier(client, "test-model", extra_body={}, max_retries=2)  # type: ignore[arg-type]
    result = await verifier.verify_batch(
        ["ctx 1"],
        [EntailmentRequest(check_id="s1_p1", passage_ids=(1,), statement="klaim")],
    )
    assert client.calls == 2
    assert result["s1_p1"] == EntailmentJudgment("supported", "ok")

    credit_client = _StubClient([InsufficientCreditsError("402")])
    credit_verifier = OpenRouterCitationVerifier(credit_client, "test-model", extra_body={})  # type: ignore[arg-type]
    with pytest.raises(InsufficientCreditsError):
        await credit_verifier.verify_batch(
            ["ctx 1"],
            [EntailmentRequest(check_id="s1_p1", passage_ids=(1,), statement="klaim")],
        )
    assert credit_client.calls == 1


def test_metric_resolvers_and_cli_parsing_keep_citation_opt_in() -> None:
    assert resolve_metrics(None, include_passage_recall=True) == (
        "faithfulness",
        "context_recall",
        "factual_correctness",
        "passage_recall",
    )
    assert "citation_recall" in resolve_metrics(("citation",), include_passage_recall=False)
    assert resolve_metrics(("citation_validity",), include_passage_recall=False) == (
        "citation_validity",
    )
    assert "citation_recall" not in resolve_multiturn_metrics(None, include_passage_recall=True)
    assert "citation_recall" in resolve_multiturn_metrics(
        ("all", "citation"), include_passage_recall=False
    )

    parsed = parse_args(
        ["evaluate", "--dataset", "ds.jsonl", "--metrics", "all", "citation", "--formats", "all"]
    )
    assert parsed.metrics == ["all", "citation"]
    assert _passthrough_args(parsed)[:3] == ["--metrics", "all", "citation"]


async def test_single_turn_offline_citation_validity_requires_no_api_key(tmp_path: Path) -> None:
    dataset_path = tmp_path / "ds.jsonl"
    write_dataset(
        dataset_path,
        [
            DatasetSample(
                id="q1", user_input="Q1?", reference="R1.", metadata={"answerable": True}
            ),
            DatasetSample(
                id="q2", user_input="Q2?", reference="Tidak ada.", metadata={"answerable": False}
            ),
        ],
    )
    fixture_path = tmp_path / "resp.json"
    fixture_path.write_text(
        json.dumps(
            {
                "q1": {"response": "Fakta [1] dan [5].", "retrieved_contexts": ["ctx 1"]},
                "q2": {"response": "Informasi tidak tersedia.", "retrieved_contexts": []},
            }
        ),
        encoding="utf-8",
    )

    config = EvaluationConfig(
        dataset_path=dataset_path,
        mode="fixture",
        fixture_path=fixture_path,
        output_dir=tmp_path / "out",
        run_name="val_only",
        openrouter=None,
        metrics=("citation_validity",),
        output_formats=("json", "csv", "markdown"),
    )
    report = await run_evaluation(config)

    assert report["run"]["models"]["judge"] == "none (deterministic)"
    assert report["aggregate"]["metrics"]["citation_validity"] == {"mean": 0.75, "scored": 2}
    assert report["aggregate"]["citation_summary"]["validity_micro"]["invalid_markers"] == 1
    assert report["aggregate"]["citation_summary"]["validity_micro"]["empty_context_clean"] == 1
    assert (tmp_path / "out" / "val_only.md").is_file()


async def test_single_turn_citation_scoring_resume_and_live_response_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "ds.jsonl"
    write_dataset(
        dataset_path,
        [DatasetSample(id="q1", user_input="Syarat cuti?", reference="Lunas DPP.")],
    )
    legacy_report = tmp_path / "legacy_report.json"
    legacy_report.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run": {"name": "old", "retrieval": {"strategy": "reranker", "top_k": 5}},
                "aggregate": {
                    "sample_count": 1,
                    "metrics": {"faithfulness": {"mean": 0.9, "scored": 1}},
                },
                "usage": {"total_tokens": 50},
                "samples": [
                    {
                        "id": "q1",
                        "user_input": "Syarat cuti?",
                        "response": "Harus lunas DPP [1].",
                        "retrieved_contexts": ["Syarat cuti akademik adalah lunas DPP."],
                        "retrieved_chunks": [],
                        "scores": {"faithfulness": 0.9},
                        "failures": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    fake = _FakeVerifier(lambda _p, _s: EntailmentJudgment("supported", "Match"))
    monkeypatch.setattr("src.eval.evaluate.OpenRouterCitationVerifier", lambda *a, **kw: fake)
    monkeypatch.setattr(
        "ragas.aevaluate",
        lambda **_: (_ for _ in ()).throw(AssertionError("RAGAS should not run on cached scores")),
    )

    # Resume legacy RAGAS report adding citation metrics -> keeps faithfulness, adds citations.
    config = EvaluationConfig(
        dataset_path=dataset_path,
        mode="fixture",
        fixture_path=legacy_report,
        resume_from=legacy_report,
        output_dir=tmp_path / "out",
        run_name="resumed_cit",
        openrouter=OpenRouterSettings(api_key="test-key"),
        metrics=("faithfulness", "citation"),
        output_formats=("all",),
    )
    report = await run_evaluation(config)

    assert report["aggregate"]["metrics"]["faithfulness"] == {"mean": 0.9, "scored": 1}
    assert report["aggregate"]["metrics"]["citation_recall"] == {"mean": 1.0, "scored": 1}
    assert report["aggregate"]["metrics"]["citation_precision"] == {"mean": 1.0, "scored": 1}
    assert report["aggregate"]["citation_summary"]["qian_micro"]["f1"] == 1.0
    assert "Citation summary (dataset-level micro)" in (
        tmp_path / "out" / "resumed_cit.md"
    ).read_text(encoding="utf-8")
    comparison = build_comparison([report])
    assert "citation_f1" in comparison["datasets"][0]["metrics"]

    # Verify live mode with citation-only metrics keeps generate_responses=True.
    captured_kwargs: dict[str, Any] = {}

    class _FakeLive:
        def __init__(self, **kwargs: Any) -> None:
            captured_kwargs.update(kwargs)

        def initialize(self) -> None:
            pass

        async def run_one(self, sample: DatasetSample) -> SampleResult:
            return SampleResult(
                sample=sample,
                response="Harus lunas DPP [1].",
                retrieved_contexts=["Syarat cuti akademik adalah lunas DPP."],
            )

    monkeypatch.setattr("src.eval.evaluate._index_info", lambda *_, **__: ("col", 5, None))
    monkeypatch.setattr("src.eval.evaluate.LivePipeline", _FakeLive)
    live_config = EvaluationConfig(
        dataset_path=dataset_path,
        mode="live",
        output_dir=tmp_path / "live_out",
        run_name="live_cit",
        openrouter=OpenRouterSettings(api_key="test-key"),
        metrics=("citation",),
    )
    live_report = await run_evaluation(live_config)
    assert captured_kwargs.get("generate_responses", True) is True
    assert live_report["run"]["models"]["pipeline"] != "none"


async def test_multiturn_citation_evaluation_and_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    convs = [
        ConversationSample(
            id="mt1",
            turns=(
                TurnSample(user_input="Halo", metadata={"turn_type": "greeting"}),
                TurnSample(
                    user_input="Berapa SKS?",
                    reference="18 SKS.",
                    metadata={"turn_type": "initial", "answerable": True},
                ),
                TurnSample(
                    user_input="Cek NIM saya",
                    reference="Tidak tersedia.",
                    metadata={"turn_type": "unanswerable", "answerable": False},
                ),
            ),
            metadata={"category": "mixed", "topic": "kurikulum", "dataset_version": "v1"},
        )
    ]
    dataset_path = tmp_path / "mt.jsonl"
    write_multiturn_dataset(dataset_path, convs)

    fixture_path = tmp_path / "mt.responses.json"
    fixture_path.write_text(
        json.dumps(
            {
                "mt1": {
                    "turns": [
                        {"response": "Halo juga!", "retrieved_contexts": []},
                        {
                            "response": "Total 18 SKS [1].",
                            "retrieved_contexts": ["Total 18 SKS."],
                            # Stale prior-run metric failure must not leak into a fresh fixture run.
                            "failures": {"faithfulness": "RAGAS returned no score"},
                        },
                        {"response": "Data NIM tidak tersedia.", "retrieved_contexts": []},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    fake = _FakeVerifier(lambda _p, _s: EntailmentJudgment("supported", "Stated"))
    monkeypatch.setattr(
        "src.eval.multiturn.evaluate.OpenRouterCitationVerifier", lambda *a, **kw: fake
    )

    config = MultiTurnEvaluationConfig(
        dataset_path=dataset_path,
        mode="fixture",
        fixture_path=fixture_path,
        output_dir=tmp_path / "mt_out",
        run_name="mt_cit",
        openrouter=OpenRouterSettings(api_key="test-key"),
        metrics=("citation",),
        output_formats=("all",),
    )
    report = await run_multiturn_evaluation(config)

    turns = report["conversations"][0]["turns"]
    assert turns[0]["skipped"]["citation_validity"] == "Non-evaluative turn"
    assert turns[0]["skipped"]["citation_recall"] == "Non-evaluative turn"
    assert turns[1]["scores"]["citation_recall"] == 1.0
    assert turns[1]["scores"]["citation_precision"] == 1.0
    assert "faithfulness" not in turns[1]["failures"]
    assert turns[1]["citation_audit"]["entailment_evaluated"] is True
    assert turns[2]["scores"]["citation_validity"] == 1.0
    assert turns[2]["skipped"]["citation_recall"] == "No retrieved contexts on unanswerable turn"
    assert report["aggregate"]["citation_summary"]["qian_micro"]["f1"] == 1.0
    assert report["aggregate"]["citation_summary"]["validity_micro"]["empty_context_clean"] == 1
    assert "Citation summary (dataset-level micro)" in (
        tmp_path / "mt_out" / "mt_cit.md"
    ).read_text(encoding="utf-8")

    comparison = build_multiturn_comparison([report])
    assert "citation_f1" in comparison["datasets"][0]["metrics"]
