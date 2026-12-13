# Direktori Eksperimen & Evaluasi PASsistant

Struktur direktori evaluasi dipisahkan antara pekerjaan aktif Bab V skripsi, arsip eksperimen terdahulu, dataset fixture, utilitas script, dan laporan lokal hasil run.

## Peta Folder

| Lokasi | Isi | Status |
|---|---|---|
| [`experiments/rag_evaluation/`](rag_evaluation/README.md) | Paket evaluasi RAG aktif (`corpus.json`, `development.jsonl`, `final.jsonl`, `scenarios.jsonl`, `review.md`) | **Aktif** |
| `experiments/archive/2026-10_rag_tuning/` | Eksperimen baseline A, tuning prompt `concise_v1..v6`, dan evaluasi GraphRAG offline (`FINAL_RESULTS.md`, `log.md`, `prompts/`, `results/`) | Arsip |
| `experiments/archive/2026-11_chunking/` | Laporan perbandingan character vs token chunking (`chunking_recall_comparison.md`) | Arsip |
| `tests/fixtures/eval/` | Testset skema terbaru (`public_beta_v1.jsonl` .. `public_beta_v1_2.jsonl`, `d1_legacy30_v1.jsonl`, `d2_legacy35_v1.jsonl`) | Referensi / sumber soal |
| `tests/fixtures/legacy/` | Dataset JSONL format lama (`ragas_dataset*.jsonl`, `140726_*.jsonl`, `1.2.jsonl`) | Arsip |
| `scripts/rag_evaluation.py` & `scripts/rag_passages.py` | CLI cek offline, capture LangGraph, dan hitung Passage Recall | **Aktif** |
| `scripts/eval_tools/` | Script bantu ad-hoc (konversi testset lama, koreksi referensi, debug metrik RAGAS, batch run) | Utilitas |
| `src/eval/reports/` *(gitignored)* | Output lokal tiap run evaluasi (mis. `src/eval/reports/rag_evaluation/final-01/`); run lama diarsipkan di `src/eval/reports/_archive/` | Output lokal |

## Perintah Cepat

```powershell
# 1. Validasi offline paket evaluasi RAG (tanpa API key)
uv run --offline --no-sync python -m scripts.rag_evaluation check

# 2. Validasi dataset JSONL skema terbaru
uv run ragas-eval validate --dataset experiments/rag_evaluation/final.jsonl
```

Lihat [docs/evaluation.md](../docs/evaluation.md) untuk panduan lengkap CLI `ragas-eval` dan [experiments/rag_evaluation/README.md](rag_evaluation/README.md) untuk prosedur lengkap evaluasi RAG.
