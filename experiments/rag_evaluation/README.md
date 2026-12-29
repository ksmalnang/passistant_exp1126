# Evaluasi RAG PASsistant

Direktori ini menyimpan dataset evaluasi RAG yang sudah ditata ulang terhadap korpus aktif (`ocr-cache-v2`), ringkasan dan katalog Markdown untuk kebutuhan laporan, batch asli untuk penelusuran, serta arsip penyusunan sebelumnya. Semua perintah PowerShell di bawah dijalankan dari akar repo.

## Struktur Folder

| Path | Isi | Peran |
|---|---|---|
| [`datasets/single_turn_v1.jsonl`](datasets/single_turn_v1.jsonl) | 105 pertanyaan (`ST-001`..`ST-105`: 38 `simple`, 22 `conditional`, 44 `multi_doc`, 1 `unanswerable`) | **Dataset aktif single-turn** |
| [`datasets/multi_turn_v1.jsonl`](datasets/multi_turn_v1.jsonl) | 20 percakapan, 59 turn (`MT-001`..`MT-020`: 8 `follow_up`, 5 `multi_doc`, 3 `topic_switch`, 2 `ambiguous`, 2 `unanswerable`) | **Dataset aktif multi-turn** |
| [`summary/dataset_overview.md`](summary/dataset_overview.md) | Inventaris korpus, statistik distribusi, dan pemetaan ID baru ke ID lama (`src/eval/reports/`) | **Ringkasan laporan** |
| [`summary/catalog_single_turn.md`](summary/catalog_single_turn.md) | Tabel lengkap `ST-001`..`ST-105` | **Lampiran / katalog** |
| [`summary/catalog_multi_turn.md`](summary/catalog_multi_turn.md) | Tabel lengkap `MT-001`..`MT-020` per turn | **Lampiran / katalog** |
| [`corpus.json`](corpus.json) | Identitas 4 PDF aktif (366 hal.), edisi, SHA-256 PDF & teks OCR, dan status halaman (`ocr-cache-v2`) | Inventaris korpus aktif |
| `batches/single_turn/` | 6 batch JSONL single-turn asli | Provenance |
| `batches/multi_turn/` | 2 batch JSONL multi-turn asli | Provenance |
| `archive/previous_merges/` | `merged_20261227_200907.jsonl` (gabungan 95 soal sebelumnya) | Arsip |
| `archive/sample_pack_nov2026/` | Contoh awal `development.jsonl`, `final.jsonl`, `scenarios.jsonl`, dan `review.md` | Arsip (lihat catatan di bawah) |

## Konvensi Pengurutan dan Metadata

- **Single-turn (`ST-001`..`ST-105`)**: diurutkan berdasarkan kelompok (`simple` → `conditional` → `multi_doc` → `unanswerable`), lalu kategori `topic` (9 kategori), `subtopic`, dokumen sumber utama, `original_dataset`, dan `original_id`.
- **Multi-turn (`MT-001`..`MT-020`)**: diurutkan berdasarkan `category` (`follow_up` → `multi_doc` → `topic_switch` → `ambiguous` → `unanswerable`), lalu kategori `topic` (9 kategori), `subtopic`, `original_dataset`, dan `original_id`.
- **Metadata standar**:
  - `topic`: 9 kategori besar untuk tabel laporan (`Kurikulum & Mata Kuliah`, `MBKM`, `Administrasi Akademik & Cuti`, `Tugas Akhir & Kerja Praktek`, `Perkuliahan, Ujian & Penilaian`, `Evaluasi, Pelanggaran & Sanksi`, `Kelulusan & Wisuda`, `Kemahasiswaan & Tata Tertib`, `Fasilitas & Umum Unpas`).
  - `subtopic`: label topik asli dari batch sumber.
  - `source_refs[].file`: diseragamkan ke judul resmi dokumen pada `corpus.json` (termasuk pada `multi_turn_v1.jsonl`).
  - `original_dataset`, `original_id` (dan `original_split` pada single-turn): menjaga keterlacakan ke laporan evaluasi terdahulu di `src/eval/reports/`.
  - `dataset_version`: `"v1"`; `source_doc_version`: `"ocr-cache-v2"`.
- Teks `user_input`, `standalone_query`, `reference`, dan `reference_contexts` dipertahankan persis sama dengan batch aslinya. Seluruh 356 span `source_refs` (242 single-turn + 114 multi-turn) telah diverifikasi cocok terhadap `data/processed/ocr_cache` sesuai SHA-256 `corpus.json`.

## Perintah Validasi & Evaluasi

```powershell
# Validasi skema dataset aktif (offline, tanpa API key)
uv run ragas-eval validate --dataset experiments/rag_evaluation/datasets/single_turn_v1.jsonl
uv run ragas-eval validate-multiturn --dataset experiments/rag_evaluation/datasets/multi_turn_v1.jsonl

# Evaluasi live (memerlukan Qdrant & kredensial OpenRouter)
uv run ragas-eval evaluate --dataset experiments/rag_evaluation/datasets/single_turn_v1.jsonl --mode live --formats all
uv run ragas-eval evaluate-multiturn --dataset experiments/rag_evaluation/datasets/multi_turn_v1.jsonl --mode live --formats all
```

Untuk panduan lengkap CLI `ragas-eval`, metrik RAGAS, sitasi, dan perbandingan strategi retrieval, lihat [`docs/evaluation.md`](../../docs/evaluation.md).

## Catatan Arsip `sample_pack_nov2026`

Berkas `development.jsonl`, `final.jsonl`, `scenarios.jsonl`, dan `review.md` pada `archive/sample_pack_nov2026/` merupakan contoh awal dari sesi penyusunan 29 November 2026 dan diarsipkan karena masih merujuk UUID dokumen sebelum `ocr-cache-v2` (termasuk juknis UTS Genap 2024/2025 yang sudah tidak ada di OCR cache aktif). `scripts/rag_evaluation.py` dan `tests/unit/eval/test_rag_evaluation_inputs.py` telah diarahkan ke folder arsip tersebut; perintah `scripts/rag_evaluation.py check` membutuhkan `corpus.json` dan OCR cache yang cocok dengan UUID versi lama itu.
