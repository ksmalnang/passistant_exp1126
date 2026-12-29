# Ringkasan Dataset Evaluasi RAG PASsistant

Dokumen ini dirangkum otomatis dari dataset aktif terverifikasi (`datasets/single_turn_v1.jsonl`, `datasets/multi_turn_v1.jsonl`) dan inventaris korpus (`corpus.json`, versi `ocr-cache-v2`).

## 1. Inventaris Korpus Dokumen Aktif

Versi korpus: `ocr-cache-v2` (4 dokumen PDF, total 366 halaman fisik).

| Singkatan | Judul Resmi | Edisi | Hal. | Status OCR | Document ID | SHA-256 PDF (12 kar.) |
|---|---|---|---:|---|---|---|
| Daftar MK | Daftar Mata Kuliah Program Studi Informatika | - | 7 | success: 7 | `74a3bbb1-08ad-4f2e-acba-3eb8f321f5b4` | `48dab30b163d` |
| Kurikulum 2021 | Kurikulum Teknik Informatika Unpas | 2021, versi publik tanpa RPS | 107 | success: 107 | `7c387d51-283b-4187-aacd-57cff0700a14` | `451a7babf0d2` |
| Panduan Akademik 2023/2024 | Buku Panduan Akademik FT Unpas | 2023/2024 | 130 | success: 129, empty: 1 (hal. [10]) | `80842d70-1d93-4a95-9f4f-556a27c0f290` | `9eca7b650226` |
| Pedoman Kemahasiswaan | Pola Pembinaan dan Pengembangan Kegiatan Kemahasiswaan Unpas | - | 122 | success: 122 | `f8acf878-e53d-432d-ac2d-dd37db8808a7` | `3e8603db176c` |

## 2. Ringkasan Dataset Aktif

| Dataset | File | Jumlah | Rentang ID | Kutipan Rujukan | Answerable / Unanswerable |
|---|---|---:|---|---:|---|
| Single-Turn | `datasets/single_turn_v1.jsonl` | 105 pertanyaan | `ST-001`..`ST-105` | 242 span | 104 answerable, 1 unanswerable |
| Multi-Turn | `datasets/multi_turn_v1.jsonl` | 20 percakapan (59 turn; 57 evaluatif) | `MT-001`..`MT-020` | 114 span | 55 turn answerable, 2 turn unanswerable |

Catatan: seluruh span `source_refs` pada kedua dataset (total 356 kutipan) telah diverifikasi cocok persis terhadap teks OCR lokal (`data/processed/ocr_cache`, SHA-256 sesuai `corpus.json`). Panjang percakapan multi-turn: min 2 turn, maks 3 turn, rata-rata 2.95 turn/percakapan.

## 3. Distribusi Dataset Single-Turn (`ST-001`..`ST-105`)

### 3.1 Berdasarkan Kelompok Tipe Pertanyaan

| Kelompok | `question_type` | `answerable` | Jumlah | Persentase |
|---|---|---|---:|---:|
| Simple | `simple` | `true` | 38 | 36.2% |
| Conditional | `conditional` | `true` | 22 | 21.0% |
| Multi-Doc | `multi_doc` | `true` | 44 | 41.9% |
| Unanswerable | `simple` | `false` | 1 | 1.0% |
| **Total** | | | **105** | **100.0%** |

### 3.2 Berdasarkan Kategori Topik (dan Subtopik Asli)

| Kategori Topik | Single-Turn | Multi-Turn | Rincian Subtopik Single-Turn |
|---|---:|---:|---|
| Kurikulum & Mata Kuliah | 17 | 3 | kurikulum (17) |
| MBKM | 10 | 2 | MBKM (10) |
| Administrasi Akademik & Cuti | 17 | 2 | cuti akademik (9), KRS (2), administrasi akademik (2), pembayaran DPP (2), perubahan rencana studi (1), perwalian (1) |
| Tugas Akhir & Kerja Praktek | 10 | 2 | tugas akhir (8), kerja praktek (2) |
| Perkuliahan, Ujian & Penilaian | 12 | 2 | penilaian (4), UTS dan UAS (2), masa studi (2), perkuliahan (2), remedial (1), ujian susulan (1) |
| Evaluasi, Pelanggaran & Sanksi | 16 | 3 | sanksi akademik (7), evaluasi kinerja akademik (5), pelanggaran akademik (2), kode etik (1), sanksi berat (1) |
| Kelulusan & Wisuda | 6 | 2 | kelulusan (3), wisuda (2), predikat kelulusan (1) |
| Kemahasiswaan & Tata Tertib | 13 | 3 | organisasi kemahasiswaan (5), tata tertib (4), beasiswa (2), kemahasiswaan (2) |
| Fasilitas & Umum Unpas | 4 | 1 | sejarah Unpas (2), laboratorium (1), perpustakaan (1) |
| **Total** | **105** | **20** | |

### 3.3 Cakupan Dokumen Sumber (Single-Turn)

| Dokumen Sumber | Jumlah Soal yang Merujuk | Persentase dari 105 Soal |
|---|---:|---:|
| Daftar MK (`MatakuliahList.pdf`) | 12 | 11.4% |
| Kurikulum 2021 (`Kurikulum Teknik Informatika Unpas 2021 (versi Publik - Tanpa RPS).pdf`) | 19 | 18.1% |
| Panduan Akademik 2023/2024 (`Wadek1-Buku Panduan Akademik FT Unpas 2023-2024 Publish.pdf`) | 68 | 64.8% |
| Pedoman Kemahasiswaan (`Buku Pedoman Kemahasiswaan.pdf`) | 22 | 21.0% |

Komposisi jumlah dokumen per soal single-turn: **0 dokumen (unanswerable)**: 1, **1 dokumen**: 87, **2 dokumen**: 17. Catatan: label `multi_doc` mencakup pula soal lintas bagian dalam satu dokumen.

## 4. Distribusi Dataset Multi-Turn (`MT-001`..`MT-020`)

### 4.1 Berdasarkan Kategori Percakapan

| Kategori | Label | Percakapan | Persentase | Total Turn |
|---|---|---:|---:|---:|
| `follow_up` | Follow-Up | 8 | 40.0% | 24 |
| `multi_doc` | Multi-Doc | 5 | 25.0% | 14 |
| `topic_switch` | Topic Switch | 3 | 15.0% | 9 |
| `ambiguous` | Ambiguous | 2 | 10.0% | 6 |
| `unanswerable` | Unanswerable | 2 | 10.0% | 6 |
| **Total** | | **20** | **100.0%** | **59** |

### 4.2 Berdasarkan Jenis Turn dan Cakupan Dokumen

| Jenis Turn (`turn_type`) | Jumlah Turn |
|---|---:|
| `follow_up` | 32 |
| `initial` | 20 |
| `topic_switch` | 3 |
| `greeting` | 2 |
| `unanswerable` | 2 |

| Dokumen Sumber | Jumlah Turn Merujuk | Jumlah Percakapan Merujuk |
|---|---:|---:|
| Daftar MK | 4 | 2 |
| Kurikulum 2021 | 10 | 5 |
| Panduan Akademik 2023/2024 | 35 | 15 |
| Pedoman Kemahasiswaan | 9 | 5 |

## 5. Asal Batch Asli

| File Batch Asli | Lokasi | Jenis | Jumlah Item |
|---|---|---|---:|
| `20261214_150327_passage_recall.jsonl` | `batches/single_turn/20261214_150327_passage_recall.jsonl` | Single-Turn | 30 soal |
| `20261214_234630.jsonl` | `batches/single_turn/20261214_234630.jsonl` | Single-Turn | 15 soal |
| `20261216_025308.jsonl` | `batches/single_turn/20261216_025308.jsonl` | Single-Turn | 20 soal |
| `20261217_153000.jsonl` | `batches/single_turn/20261217_153000.jsonl` | Single-Turn | 10 soal |
| `20261217_163514.jsonl` | `batches/single_turn/20261217_163514.jsonl` | Single-Turn | 20 soal |
| `20261229_citation_eval_10.jsonl` | `batches/single_turn/20261229_citation_eval_10.jsonl` | Single-Turn | 10 soal |
| `multiturn_20261223_202319.jsonl` | `batches/multi_turn/multiturn_20261223_202319.jsonl` | Multi-Turn | 10 percakapan (29 turn) |
| `multiturn_20261224_051335.jsonl` | `batches/multi_turn/multiturn_20261224_051335.jsonl` | Multi-Turn | 10 percakapan (30 turn) |

## 6. Pemetaan ID Baru ke ID Lama (Penelusuran `src/eval/reports/`)

### 6.1 Single-Turn (`ST-001`..`ST-105`)

| ID Baru | Kelompok | Topik | Batch Asli | ID Batch | ID `merged_20261227` |
|---|---|---|---|---|---|
| `ST-001` | Simple | Kurikulum & Mata Kuliah | `20261214_150327_passage_recall.jsonl` | `pr_027` | `q_027` |
| `ST-002` | Simple | Kurikulum & Mata Kuliah | `20261214_150327_passage_recall.jsonl` | `pr_001` | `q_001` |
| `ST-003` | Simple | Kurikulum & Mata Kuliah | `20261214_150327_passage_recall.jsonl` | `pr_007` | `q_007` |
| `ST-004` | Simple | Kurikulum & Mata Kuliah | `20261214_150327_passage_recall.jsonl` | `pr_029` | `q_029` |
| `ST-005` | Simple | Kurikulum & Mata Kuliah | `20261216_025308.jsonl` | `q_016` | `q_061` |
| `ST-006` | Simple | Kurikulum & Mata Kuliah | `20261216_025308.jsonl` | `q_017` | `q_062` |
| `ST-007` | Simple | MBKM | `20261214_150327_passage_recall.jsonl` | `pr_004` | `q_004` |
| `ST-008` | Simple | MBKM | `20261214_150327_passage_recall.jsonl` | `pr_018` | `q_018` |
| `ST-009` | Simple | MBKM | `20261214_150327_passage_recall.jsonl` | `pr_026` | `q_026` |
| `ST-010` | Simple | MBKM | `20261214_234630.jsonl` | `q_005` | `q_035` |
| `ST-011` | Simple | MBKM | `20261216_025308.jsonl` | `q_011` | `q_056` |
| `ST-012` | Simple | Administrasi Akademik & Cuti | `20261229_citation_eval_10.jsonl` | `ct_008` | - |
| `ST-013` | Simple | Administrasi Akademik & Cuti | `20261214_150327_passage_recall.jsonl` | `pr_017` | `q_017` |
| `ST-014` | Simple | Administrasi Akademik & Cuti | `20261214_150327_passage_recall.jsonl` | `pr_028` | `q_028` |
| `ST-015` | Simple | Administrasi Akademik & Cuti | `20261214_234630.jsonl` | `q_012` | `q_042` |
| `ST-016` | Simple | Administrasi Akademik & Cuti | `20261216_025308.jsonl` | `q_012` | `q_057` |
| `ST-017` | Simple | Administrasi Akademik & Cuti | `20261214_234630.jsonl` | `q_004` | `q_034` |
| `ST-018` | Simple | Tugas Akhir & Kerja Praktek | `20261214_234630.jsonl` | `q_013` | `q_043` |
| `ST-019` | Simple | Tugas Akhir & Kerja Praktek | `20261214_150327_passage_recall.jsonl` | `pr_002` | `q_002` |
| `ST-020` | Simple | Tugas Akhir & Kerja Praktek | `20261214_150327_passage_recall.jsonl` | `pr_008` | `q_008` |
| `ST-021` | Simple | Tugas Akhir & Kerja Praktek | `20261214_234630.jsonl` | `q_008` | `q_038` |
| `ST-022` | Simple | Tugas Akhir & Kerja Praktek | `20261216_025308.jsonl` | `q_013` | `q_058` |
| `ST-023` | Simple | Perkuliahan, Ujian & Penilaian | `20261214_150327_passage_recall.jsonl` | `pr_010` | `q_010` |
| `ST-024` | Simple | Perkuliahan, Ujian & Penilaian | `20261214_234630.jsonl` | `q_001` | `q_031` |
| `ST-025` | Simple | Perkuliahan, Ujian & Penilaian | `20261229_citation_eval_10.jsonl` | `ct_006` | - |
| `ST-026` | Simple | Evaluasi, Pelanggaran & Sanksi | `20261214_150327_passage_recall.jsonl` | `pr_023` | `q_023` |
| `ST-027` | Simple | Evaluasi, Pelanggaran & Sanksi | `20261214_150327_passage_recall.jsonl` | `pr_014` | `q_014` |
| `ST-028` | Simple | Kelulusan & Wisuda | `20261214_150327_passage_recall.jsonl` | `pr_020` | `q_020` |
| `ST-029` | Simple | Kemahasiswaan & Tata Tertib | `20261229_citation_eval_10.jsonl` | `ct_002` | - |
| `ST-030` | Simple | Kemahasiswaan & Tata Tertib | `20261214_150327_passage_recall.jsonl` | `pr_025` | `q_025` |
| `ST-031` | Simple | Kemahasiswaan & Tata Tertib | `20261214_234630.jsonl` | `q_015` | `q_045` |
| `ST-032` | Simple | Kemahasiswaan & Tata Tertib | `20261216_025308.jsonl` | `q_001` | `q_046` |
| `ST-033` | Simple | Kemahasiswaan & Tata Tertib | `20261216_025308.jsonl` | `q_002` | `q_047` |
| `ST-034` | Simple | Kemahasiswaan & Tata Tertib | `20261216_025308.jsonl` | `q_019` | `q_064` |
| `ST-035` | Simple | Fasilitas & Umum Unpas | `20261214_234630.jsonl` | `q_010` | `q_040` |
| `ST-036` | Simple | Fasilitas & Umum Unpas | `20261229_citation_eval_10.jsonl` | `ct_001` | - |
| `ST-037` | Simple | Fasilitas & Umum Unpas | `20261214_150327_passage_recall.jsonl` | `pr_012` | `q_012` |
| `ST-038` | Simple | Fasilitas & Umum Unpas | `20261216_025308.jsonl` | `q_020` | `q_065` |
| `ST-039` | Conditional | MBKM | `20261214_150327_passage_recall.jsonl` | `pr_006` | `q_006` |
| `ST-040` | Conditional | MBKM | `20261214_234630.jsonl` | `q_006` | `q_036` |
| `ST-041` | Conditional | MBKM | `20261217_153000.jsonl` | `gr_009` | `q_074` |
| `ST-042` | Conditional | Administrasi Akademik & Cuti | `20261214_234630.jsonl` | `q_011` | `q_041` |
| `ST-043` | Conditional | Administrasi Akademik & Cuti | `20261217_163514.jsonl` | `gr_009` | `q_084` |
| `ST-044` | Conditional | Administrasi Akademik & Cuti | `20261216_025308.jsonl` | `q_004` | `q_049` |
| `ST-045` | Conditional | Administrasi Akademik & Cuti | `20261229_citation_eval_10.jsonl` | `ct_005` | - |
| `ST-046` | Conditional | Tugas Akhir & Kerja Praktek | `20261216_025308.jsonl` | `q_014` | `q_059` |
| `ST-047` | Conditional | Tugas Akhir & Kerja Praktek | `20261214_234630.jsonl` | `q_007` | `q_037` |
| `ST-048` | Conditional | Perkuliahan, Ujian & Penilaian | `20261216_025308.jsonl` | `q_009` | `q_054` |
| `ST-049` | Conditional | Perkuliahan, Ujian & Penilaian | `20261216_025308.jsonl` | `q_003` | `q_048` |
| `ST-050` | Conditional | Perkuliahan, Ujian & Penilaian | `20261217_163514.jsonl` | `gr_013` | `q_088` |
| `ST-051` | Conditional | Perkuliahan, Ujian & Penilaian | `20261214_150327_passage_recall.jsonl` | `pr_016` | `q_016` |
| `ST-052` | Conditional | Perkuliahan, Ujian & Penilaian | `20261214_150327_passage_recall.jsonl` | `pr_009` | `q_009` |
| `ST-053` | Conditional | Evaluasi, Pelanggaran & Sanksi | `20261214_150327_passage_recall.jsonl` | `pr_022` | `q_022` |
| `ST-054` | Conditional | Evaluasi, Pelanggaran & Sanksi | `20261229_citation_eval_10.jsonl` | `ct_007` | - |
| `ST-055` | Conditional | Evaluasi, Pelanggaran & Sanksi | `20261214_234630.jsonl` | `q_003` | `q_033` |
| `ST-056` | Conditional | Evaluasi, Pelanggaran & Sanksi | `20261216_025308.jsonl` | `q_008` | `q_053` |
| `ST-057` | Conditional | Evaluasi, Pelanggaran & Sanksi | `20261214_150327_passage_recall.jsonl` | `pr_013` | `q_013` |
| `ST-058` | Conditional | Evaluasi, Pelanggaran & Sanksi | `20261214_150327_passage_recall.jsonl` | `pr_021` | `q_021` |
| `ST-059` | Conditional | Kelulusan & Wisuda | `20261216_025308.jsonl` | `q_005` | `q_050` |
| `ST-060` | Conditional | Kemahasiswaan & Tata Tertib | `20261216_025308.jsonl` | `q_018` | `q_063` |
| `ST-061` | Multi-Doc | Kurikulum & Mata Kuliah | `20261217_153000.jsonl` | `gr_001` | `q_066` |
| `ST-062` | Multi-Doc | Kurikulum & Mata Kuliah | `20261217_163514.jsonl` | `gr_001` | `q_076` |
| `ST-063` | Multi-Doc | Kurikulum & Mata Kuliah | `20261217_163514.jsonl` | `gr_002` | `q_077` |
| `ST-064` | Multi-Doc | Kurikulum & Mata Kuliah | `20261217_163514.jsonl` | `gr_003` | `q_078` |
| `ST-065` | Multi-Doc | Kurikulum & Mata Kuliah | `20261217_163514.jsonl` | `gr_004` | `q_079` |
| `ST-066` | Multi-Doc | Kurikulum & Mata Kuliah | `20261217_163514.jsonl` | `gr_005` | `q_080` |
| `ST-067` | Multi-Doc | Kurikulum & Mata Kuliah | `20261217_163514.jsonl` | `gr_006` | `q_081` |
| `ST-068` | Multi-Doc | Kurikulum & Mata Kuliah | `20261217_163514.jsonl` | `gr_007` | `q_082` |
| `ST-069` | Multi-Doc | Kurikulum & Mata Kuliah | `20261229_citation_eval_10.jsonl` | `ct_003` | - |
| `ST-070` | Multi-Doc | Kurikulum & Mata Kuliah | `20261229_citation_eval_10.jsonl` | `ct_004` | - |
| `ST-071` | Multi-Doc | Kurikulum & Mata Kuliah | `20261217_153000.jsonl` | `gr_008` | `q_073` |
| `ST-072` | Multi-Doc | MBKM | `20261216_025308.jsonl` | `q_010` | `q_055` |
| `ST-073` | Multi-Doc | MBKM | `20261217_163514.jsonl` | `gr_015` | `q_090` |
| `ST-074` | Multi-Doc | Administrasi Akademik & Cuti | `20261214_150327_passage_recall.jsonl` | `pr_015` | `q_015` |
| `ST-075` | Multi-Doc | Administrasi Akademik & Cuti | `20261217_153000.jsonl` | `gr_004` | `q_069` |
| `ST-076` | Multi-Doc | Administrasi Akademik & Cuti | `20261217_163514.jsonl` | `gr_008` | `q_083` |
| `ST-077` | Multi-Doc | Administrasi Akademik & Cuti | `20261217_153000.jsonl` | `gr_010` | `q_075` |
| `ST-078` | Multi-Doc | Administrasi Akademik & Cuti | `20261214_150327_passage_recall.jsonl` | `pr_003` | `q_003` |
| `ST-079` | Multi-Doc | Administrasi Akademik & Cuti | `20261217_163514.jsonl` | `gr_010` | `q_085` |
| `ST-080` | Multi-Doc | Tugas Akhir & Kerja Praktek | `20261217_153000.jsonl` | `gr_002` | `q_067` |
| `ST-081` | Multi-Doc | Tugas Akhir & Kerja Praktek | `20261217_153000.jsonl` | `gr_003` | `q_068` |
| `ST-082` | Multi-Doc | Tugas Akhir & Kerja Praktek | `20261217_163514.jsonl` | `gr_020` | `q_095` |
| `ST-083` | Multi-Doc | Perkuliahan, Ujian & Penilaian | `20261214_150327_passage_recall.jsonl` | `pr_011` | `q_011` |
| `ST-084` | Multi-Doc | Perkuliahan, Ujian & Penilaian | `20261216_025308.jsonl` | `q_006` | `q_051` |
| `ST-085` | Multi-Doc | Perkuliahan, Ujian & Penilaian | `20261214_234630.jsonl` | `q_002` | `q_032` |
| `ST-086` | Multi-Doc | Perkuliahan, Ujian & Penilaian | `20261217_163514.jsonl` | `gr_014` | `q_089` |
| `ST-087` | Multi-Doc | Evaluasi, Pelanggaran & Sanksi | `20261217_153000.jsonl` | `gr_006` | `q_071` |
| `ST-088` | Multi-Doc | Evaluasi, Pelanggaran & Sanksi | `20261217_163514.jsonl` | `gr_012` | `q_087` |
| `ST-089` | Multi-Doc | Evaluasi, Pelanggaran & Sanksi | `20261214_234630.jsonl` | `q_014` | `q_044` |
| `ST-090` | Multi-Doc | Evaluasi, Pelanggaran & Sanksi | `20261214_150327_passage_recall.jsonl` | `pr_030` | `q_030` |
| `ST-091` | Multi-Doc | Evaluasi, Pelanggaran & Sanksi | `20261217_163514.jsonl` | `gr_019` | `q_094` |
| `ST-092` | Multi-Doc | Evaluasi, Pelanggaran & Sanksi | `20261216_025308.jsonl` | `q_007` | `q_052` |
| `ST-093` | Multi-Doc | Evaluasi, Pelanggaran & Sanksi | `20261217_153000.jsonl` | `gr_005` | `q_070` |
| `ST-094` | Multi-Doc | Evaluasi, Pelanggaran & Sanksi | `20261214_150327_passage_recall.jsonl` | `pr_024` | `q_024` |
| `ST-095` | Multi-Doc | Kelulusan & Wisuda | `20261216_025308.jsonl` | `q_015` | `q_060` |
| `ST-096` | Multi-Doc | Kelulusan & Wisuda | `20261217_153000.jsonl` | `gr_007` | `q_072` |
| `ST-097` | Multi-Doc | Kelulusan & Wisuda | `20261217_163514.jsonl` | `gr_011` | `q_086` |
| `ST-098` | Multi-Doc | Kelulusan & Wisuda | `20261214_234630.jsonl` | `q_009` | `q_039` |
| `ST-099` | Multi-Doc | Kemahasiswaan & Tata Tertib | `20261214_150327_passage_recall.jsonl` | `pr_019` | `q_019` |
| `ST-100` | Multi-Doc | Kemahasiswaan & Tata Tertib | `20261217_163514.jsonl` | `gr_018` | `q_093` |
| `ST-101` | Multi-Doc | Kemahasiswaan & Tata Tertib | `20261229_citation_eval_10.jsonl` | `ct_009` | - |
| `ST-102` | Multi-Doc | Kemahasiswaan & Tata Tertib | `20261217_163514.jsonl` | `gr_017` | `q_092` |
| `ST-103` | Multi-Doc | Kemahasiswaan & Tata Tertib | `20261214_150327_passage_recall.jsonl` | `pr_005` | `q_005` |
| `ST-104` | Multi-Doc | Kemahasiswaan & Tata Tertib | `20261217_163514.jsonl` | `gr_016` | `q_091` |
| `ST-105` | Unanswerable | Administrasi Akademik & Cuti | `20261229_citation_eval_10.jsonl` | `ct_010` | - |

### 6.2 Multi-Turn (`MT-001`..`MT-020`)

| ID Baru | Kategori | Topik | Turn | Batch Asli | ID Batch |
|---|---|---|---:|---|---|
| `MT-001` | Follow-Up | Administrasi Akademik & Cuti | 3 | `multiturn_20261224_051335.jsonl` | `mt_015` |
| `MT-002` | Follow-Up | Administrasi Akademik & Cuti | 3 | `multiturn_20261224_051335.jsonl` | `mt_011` |
| `MT-003` | Follow-Up | Tugas Akhir & Kerja Praktek | 3 | `multiturn_20261223_202319.jsonl` | `mt_002` |
| `MT-004` | Follow-Up | Tugas Akhir & Kerja Praktek | 3 | `multiturn_20261223_202319.jsonl` | `mt_001` |
| `MT-005` | Follow-Up | Perkuliahan, Ujian & Penilaian | 3 | `multiturn_20261224_051335.jsonl` | `mt_013` |
| `MT-006` | Follow-Up | Perkuliahan, Ujian & Penilaian | 3 | `multiturn_20261224_051335.jsonl` | `mt_012` |
| `MT-007` | Follow-Up | Evaluasi, Pelanggaran & Sanksi | 3 | `multiturn_20261223_202319.jsonl` | `mt_008` |
| `MT-008` | Follow-Up | Kelulusan & Wisuda | 3 | `multiturn_20261223_202319.jsonl` | `mt_007` |
| `MT-009` | Multi-Doc | Kurikulum & Mata Kuliah | 3 | `multiturn_20261223_202319.jsonl` | `mt_004` |
| `MT-010` | Multi-Doc | Kurikulum & Mata Kuliah | 3 | `multiturn_20261224_051335.jsonl` | `mt_014` |
| `MT-011` | Multi-Doc | Kurikulum & Mata Kuliah | 3 | `multiturn_20261224_051335.jsonl` | `mt_019` |
| `MT-012` | Multi-Doc | MBKM | 3 | `multiturn_20261224_051335.jsonl` | `mt_018` |
| `MT-013` | Multi-Doc | Evaluasi, Pelanggaran & Sanksi | 2 | `multiturn_20261223_202319.jsonl` | `mt_006` |
| `MT-014` | Topic Switch | MBKM | 3 | `multiturn_20261223_202319.jsonl` | `mt_003` |
| `MT-015` | Topic Switch | Kemahasiswaan & Tata Tertib | 3 | `multiturn_20261223_202319.jsonl` | `mt_010` |
| `MT-016` | Topic Switch | Fasilitas & Umum Unpas | 3 | `multiturn_20261224_051335.jsonl` | `mt_016` |
| `MT-017` | Ambiguous | Evaluasi, Pelanggaran & Sanksi | 3 | `multiturn_20261223_202319.jsonl` | `mt_005` |
| `MT-018` | Ambiguous | Kemahasiswaan & Tata Tertib | 3 | `multiturn_20261224_051335.jsonl` | `mt_017` |
| `MT-019` | Unanswerable | Kelulusan & Wisuda | 3 | `multiturn_20261224_051335.jsonl` | `mt_020` |
| `MT-020` | Unanswerable | Kemahasiswaan & Tata Tertib | 3 | `multiturn_20261223_202319.jsonl` | `mt_009` |
