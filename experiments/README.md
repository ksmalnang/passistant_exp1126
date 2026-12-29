# Direktori Eksperimen & Evaluasi PASsistant

Struktur direktori evaluasi dipisahkan antara dataset dan ringkasan aktif Bab V skripsi, arsip eksperimen terdahulu, dataset fixture, utilitas script, dan laporan lokal hasil run.

## Peta Folder

| Lokasi | Isi | Status |
|---|---|---|
| [`experiments/rag_evaluation/`](rag_evaluation/README.md) | Dataset evaluasi terpadu (`datasets/single_turn_v1.jsonl`, `datasets/multi_turn_v1.jsonl`), ringkasan & katalog Markdown (`summary/`), `corpus.json` (`ocr-cache-v2`), batch asli (`batches/`), serta arsip (`archive/`) | **Aktif** |
| `experiments/archive/2026-10_rag_tuning/` | Eksperimen baseline A, tuning prompt `concise_v1..v6`, dan evaluasi GraphRAG offline (`FINAL_RESULTS.md`, `log.md`, `prompts/`, `results/`) | Arsip |
| `experiments/archive/2026-11_chunking/` | Laporan perbandingan character vs token chunking (`chunking_recall_comparison.md`) | Arsip |
| `tests/fixtures/eval/` | Testset skema terbaru (`public_beta_v1.jsonl` .. `public_beta_v1_2.jsonl`, `d1_legacy30_v1.jsonl`, `d2_legacy35_v1.jsonl`, `multiturn_sample_v1.jsonl`) | Referensi / sumber soal |
| `tests/fixtures/legacy/` | Dataset JSONL format lama (`ragas_dataset*.jsonl`, `140726_*.jsonl`, `1.2.jsonl`) | Arsip |
| `scripts/rag_evaluation.py` & `scripts/rag_passages.py` | CLI cek/capture paket arsip `sample_pack_nov2026` dan hitung Passage Recall | Utilitas / Arsip |
| `scripts/eval_tools/` | Script bantu ad-hoc (konversi testset lama, koreksi referensi, debug metrik RAGAS, batch run) | Utilitas |
| `src/eval/reports/` *(gitignored)* | Output lokal tiap run evaluasi; run lama diarsipkan di `src/eval/reports/_archive/` | Output lokal |

## Perintah Cepat

```powershell
# Validasi dataset JSONL aktif (offline, tanpa API key)
uv run ragas-eval validate --dataset experiments/rag_evaluation/datasets/single_turn_v1.jsonl
uv run ragas-eval validate-multiturn --dataset experiments/rag_evaluation/datasets/multi_turn_v1.jsonl
```

Lihat [docs/evaluation.md](../docs/evaluation.md) untuk panduan lengkap CLI `ragas-eval` dan [experiments/rag_evaluation/README.md](rag_evaluation/README.md) untuk peta dataset dan ringkasan laporan.
