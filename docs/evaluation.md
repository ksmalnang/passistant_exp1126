# Evaluation Guide

Panduan membuat testset, menjalankan evaluasi RAGAS, dan membandingkan strategi retrieval
pada pipeline PASsistant. OpenRouter dipakai sebagai penyedia LLM untuk pembuatan testset
maupun penilaian (judge).

Untuk mengisi tabel evaluasi skripsi, gunakan [paket evaluasi RAG](../experiments/rag_evaluation/README.md).
Paket ini menyediakan contoh testset tulisan tangan, pemeriksaan offline, dan prosedur
capture serta penilaian manual.

---

## Daftar Isi

- [Overview](#overview)
- [Prasyarat](#prasyarat)
- [Instalasi](#instalasi)
- [Format Testset](#format-testset)
  - [Skema JSONL](#skema-jsonl)
  - [Isi metadata](#isi-metadata)
  - [Pertanyaan yang tidak ada jawabannya](#pertanyaan-yang-tidak-ada-jawabannya)
- [Mode Evaluasi](#mode-evaluasi)
  - [Fixture](#fixture)
  - [Live](#live)
- [Metrics](#metrics)
- [Perintah](#perintah)
  - [validate](#validate)
  - [build-dataset](#build-dataset)
  - [evaluate](#evaluate)
  - [compare](#compare)
  - [sweep](#sweep)
- [Artefak Output](#artefak-output)
- [Membandingkan Strategi Retrieval](#membandingkan-strategi-retrieval)
- [Evaluasi Sitasi](#evaluasi-sitasi)
- [Evaluasi Multi-Turn](#evaluasi-multi-turn)
- [Environment Variables](#environment-variables)
- [Struktur Kode](#struktur-kode)
- [Troubleshooting](#troubleshooting)

---

## Overview

Seluruh alur evaluasi dijalankan lewat satu CLI:

```bash
uv run ragas-eval <command> [options]
# ekuivalen dengan
uv run python -m src.eval <command> [options]
```

| Command | Fungsi |
|---|---|
| `validate` | Memeriksa testset JSONL dan menampilkan statistiknya |
| `build-dataset` | Membuat testset dengan RAGAS dari dokumen yang sudah terindeks |
| `evaluate` | Menilai testset dengan RAGAS dan menulis laporan |
| `compare` | Menggabungkan beberapa laporan menjadi tabel perbandingan strategi |
| `sweep` | Menjalankan evaluasi live untuk setiap strategi retrieval, lalu membandingkannya |
| `validate-multiturn` | Memvalidasi testset multi-turn JSONL dan menampilkan statistik percakapan/turn |
| `evaluate-multiturn` | Menjalankan dan menilai percakapan multi-turn (per-turn RAG + `MultiTurnSample`) |
| `compare-multiturn` | Menggabungkan beberapa laporan evaluasi multi-turn lintas strategi |
| `sweep-multiturn` | Menjalankan `evaluate-multiturn --mode live` per strategi lalu membandingkannya |

Semua subcommand mendukung opsi kontrol log console:
- Default menampilkan tampilan Rich terstruktur (header run, live progress bar + ETA & biaya, baris hasil per sampel/turn, serta ringkasan akhir & diagnostik kegagalan/skor terendah) sambil membungkam log third-party (`httpx`, `qdrant_client`, `ragas`, dll.) dan log `INFO` internal pipeline; otomatis turun ke plain-text rapi saat non-TTY / piped / `NO_COLOR`.
- `-v` / `--verbose`: membuka log internal pipeline secara rinci.
- `-q` / `--quiet`: menyembunyikan progress live dan hanya menampilkan ringkasan akhir serta error.

---

## Prasyarat

- Python 3.11+ dan [UV](https://docs.astral.sh/uv/getting-started/installation/)
- `.env` terkonfigurasi minimal `OPENAI_API_KEY` (dipakai sebagai kunci OpenRouter) dan
  `OPENAI_BASE_URL`
- Untuk **live mode** dan **build-dataset**: Qdrant berjalan dan dokumen sudah diindeks

---

## Instalasi

Dependensi evaluasi terpisah dari dependensi utama:

```bash
uv sync --extra eval
```

Verifikasi:

```bash
uv run python -c "import ragas; print(ragas.__version__)"
```

> **Catatan kompatibilitas.** RAGAS 0.4.3 mengimpor
> `langchain_community.chat_models.vertexai`, yang sudah dihapus di langchain-community 0.4.x.
> Paket `src/eval/_compat.py` menyediakan stand-in untuk modul tersebut sehingga RAGAS tetap
> bisa diimpor pada jalur OpenAI-compatible (OpenRouter). Shim ini otomatis aktif saat paket
> `src.eval` diimpor dan bisa dihapus setelah RAGAS dan langchain-community selaras kembali.

---

## Format Testset

Testset hanya berisi **ground truth**. Jawaban kandidat (`response`) dan konteks hasil
retrieval (`retrieved_contexts`) tidak disimpan di testset; keduanya dihasilkan oleh pipeline
(live mode) atau dibaca dari file responses (fixture mode).

### Skema JSONL

Satu objek JSON per baris:

```jsonl
{"id":"q_001","user_input":"syarat daftar sidang skripsi apa aja?","reference":"Mahasiswa harus lulus minimal 138 SKS, sudah menyelesaikan seminar proposal, dan mengisi form pendaftaran sidang di SIAKAD.","reference_contexts":["Mahasiswa dapat mendaftar sidang skripsi apabila telah lulus minimal 138 SKS dan seminar proposal."],"metadata":{"topic":"skripsi","question_type":"multi_doc","answerable":true,"source_doc_ids":["doc_12"],"source_doc_version":"2025-05-12","author":"admin_prodi","dataset_version":"v1"}}
{"id":"q_002","user_input":"Berapa biaya legalisir ijazah?","reference":"Informasi mengenai biaya legalisir ijazah tidak tercantum dalam dokumen yang tersedia. Mahasiswa disarankan menghubungi bagian akademik.","reference_contexts":[],"metadata":{"topic":"alumni","question_type":"simple","answerable":false,"source_doc_ids":[],"source_doc_version":null,"author":"admin_prodi","dataset_version":"v1"}}
```

| Field | Tipe | Wajib | Keterangan |
|---|---|---|---|
| `id` | `str` | ✅ | ID unik pertanyaan, mis. `q_001` |
| `user_input` | `str` | ✅ | Pertanyaan mahasiswa, ditulis natural (singkatan/gaya santai boleh) |
| `reference` | `str` | ✅ | Jawaban benar yang ditulis manusia berdasarkan dokumen resmi |
| `reference_contexts` | `list[str]` | disarankan | Kutipan dokumen pendukung jawaban |
| `metadata` | `object` | ✅ | **Tidak dibaca RAGAS**; dipakai untuk analisis skor |

### Isi metadata

| Field | Contoh | Fungsi |
|---|---|---|
| `topic` | `skripsi`, `krs`, `cuti` | Analisis skor per topik |
| `question_type` | `simple`, `multi_doc`, `conditional` | Analisis per tingkat kesulitan |
| `answerable` | `true` / `false` | Menandai pertanyaan di luar cakupan dokumen |
| `source_doc_ids` | `["doc_12"]` | Dokumen sumber jawaban |
| `source_doc_version` | `"2025-05-12"` | Versi dokumen saat kunci jawaban ditulis (boleh `null`) |
| `author` | `"ksma"` | Penulis kunci jawaban |
| `dataset_version` | `"v1"` | Versi testset |

Validator memeriksa tipe `question_type` (harus `simple`/`multi_doc`/`conditional`),
`answerable` (boolean), `source_doc_ids` (list of string), dan tipe string untuk field teks.
Field lain bebas dan ikut tersimpan.

### Pertanyaan yang tidak ada jawabannya

Sertakan pertanyaan dengan `answerable: false` dan `reference_contexts` kosong (`[]`). Tulis
`reference` langsung sebagai isi jawaban fallback yang diharapkan (bukan instruksi meta seperti
*"Bot seharusnya..."*), sehingga `factual_correctness` menilai secara adil apakah jawaban jujur
menyatakan informasi tidak tersedia atau justru berhalusinasi. Karena tidak ada kutipan rujukan
di korpus, `context_recall` otomatis dilewati pada sampel `answerable: false`.

---

## Mode Evaluasi

| | Fixture | Live |
|---|---|---|
| Sumber `response` | File `--fixture` | Pipeline response generation |
| Sumber `retrieved_contexts` | File `--fixture` | Chunk hasil retrieval dari Qdrant |
| Butuh Qdrant | Tidak | Ya |
| Biaya | Hanya panggilan judge | Judge + retrieval + generate jawaban |
| Reproducible | Ya | Tergantung isi index |

### Fixture

Fixture mode **membutuhkan** file responses lewat `--fixture`; testset sendiri tidak menyimpan
jawaban. Setiap `id` di testset harus punya entri di file responses:

```json
{
  "q_001": {
    "response": "Syaratnya lulus minimal 138 SKS dan sudah seminar proposal [1].",
    "retrieved_contexts": ["Mahasiswa dapat mendaftar sidang skripsi apabila telah lulus minimal 138 SKS dan seminar proposal."]
  }
}
```

```bash
uv run ragas-eval evaluate --dataset testset.jsonl \
    --mode fixture --fixture testset.responses.json
```

File ini dihasilkan otomatis oleh `build-dataset` (lihat di bawah), sehingga hasil evaluasi
bisa direproduksi tanpa memanggil pipeline lagi.

### Live

Menjalankan pipeline retrieval dari Qdrant lalu response generation untuk setiap pertanyaan
(tanpa `RouterNode` agar evaluasi berfokus pada kualitas retrieval dan generasi jawaban; untuk
capture workflow LangGraph penuh beserta routing dan skenario multi-turn, gunakan
`scripts/rag_evaluation.py`). Live mode membutuhkan LLM aplikasi (`OPENAI_API_KEY`) dan Qdrant;
jika LLM tidak tersedia, evaluasi berhenti dengan pesan jelas alih-alih menilai jawaban fallback.

Konteks yang dikirim ke judge RAGAS (`retrieved_contexts`) diselaraskan dengan chunk yang lolos
filter generator (`CitationBuilder`, termasuk penyaringan chunk berskor negatif dan batas window
`top_k`), sedangkan metadata chunk mentah tetap disimpan di `retrieved_chunks`. Bila retrieval
menghasilkan 0 chunk, mode live memakai pesan fallback deterministik workflow tanpa memanggil LLM
generator. Sampel yang mengalami galat retrieval atau generasi dicatat pada `failures.pipeline`
dan dilewati saat penilaian judge agar tidak mengotori rata-rata skor.

```bash
uv run ragas-eval evaluate --dataset testset.jsonl --mode live --top-k 8
```

---

## Metrics

Setiap evaluasi menjalankan tiga metrik RAGAS, ditambah metrik deterministik `passage_recall`
otomatis apabila direktori OCR cache (`data/processed/ocr_cache`) tersedia (atau dipilih via
`--metrics`):

| Metrik | Tipe | Field yang dipakai |
|---|---|---|
| `faithfulness` | LLM judge (OpenRouter) | `user_input`, `response`, `retrieved_contexts` |
| `context_recall` | LLM judge (OpenRouter) | `user_input`, `retrieved_contexts`, `reference` |
| `factual_correctness(mode=f1)` | LLM judge (OpenRouter) | `response`, `reference` |
| `passage_recall` | Deterministik (tanpa LLM, 0 biaya) | `reference_contexts`, `retrieved_contexts` / `retrieved_chunks`, OCR cache |
| `citation_validity` | Deterministik (tanpa LLM, 0 biaya; opt-in) | `response` (marker `[k]`), `retrieved_contexts` |
| `citation_recall`, `citation_precision`, `citation_f1` | LLM judge (Qian et al. `arXiv:2410.11217v1`; opt-in) | `response` (marker `[k]`), `retrieved_contexts` |
| `alce_citation_recall`, `alce_citation_precision`, `alce_citation_f1` | LLM judge (ALCE Strict baseline; opt-in) | `response` (marker `[k]`), `retrieved_contexts` |

Metrik RAGAS dinilai oleh LLM judge dari OpenRouter (`Faithfulness` dan `ContextRecall` memakai
`max_retries=3`; `FactualCorrectness(mode="f1")` memakai `atomicity="low", coverage="high"` agar
seluruh kalimat jawaban tetap tercakup tanpa memecah daftar/poin secara berlebihan). Sebelum dinilai, marker sitasi (`[1]`),
penekanan Markdown (`**...**`), dan blok sumber di akhir jawaban dibersihkan terlebih dahulu.
`passage_recall` mencocokkan span karakter kutipan referensi terhadap span konteks hasil retrieval di OCR cache lokal.
Sampel dengan jawaban kosong atau gagal dihitung dicatat pada `failures` (`null`) dan **tidak**
dihitung dalam rata-rata; jumlah sampel yang berhasil di-scoring dilaporkan pada field `scored`.
Pada sampel `answerable: false`, `context_recall` dan `passage_recall` tidak dijalankan sehingga
rata-rata retrieval recall hanya mencerminkan pertanyaan yang memang memiliki bukti di korpus. Metrik yang gagal di
**semua** sampel tetap muncul dengan `mean: null` dan `scored: 0`, jadi tidak ada metrik yang
hilang dari laporan.

---

## Perintah

### validate

Memvalidasi seluruh baris testset dan menampilkan statistik ringkas (jumlah sampel, cakupan
reference context, sebaran metadata) dalam tabel console (tambahkan `--json` untuk output JSON mentah):

```bash
uv run ragas-eval validate --dataset testset.jsonl
uv run ragas-eval validate --dataset testset.jsonl --json
```

Baris dengan JSON rusak, field wajib hilang, atau metadata bertipe salah akan dilaporkan
beserta nomor barisnya, dan perintah keluar dengan status non-zero.

### build-dataset

Membuat testset sintetis dengan RAGAS `TestsetGenerator` dari chunk yang diambil dari Qdrant.
Chunk disampling merata antar dokumen agar tidak didominasi satu PDF. Secara default pipeline
asli juga dijalankan untuk menangkap `response` dan `retrieved_contexts` tiap pertanyaan dan
menyimpannya sebagai file responses *sidecar* (`<output>.responses.json`), sehingga testset
tetap bersih dan evaluasi bisa direproduksi di fixture mode.

```bash
uv run ragas-eval build-dataset --output testset.jsonl --testset-size 20
```

| Flag | Default | Keterangan |
|---|---|---|
| `--output` | *(wajib)* | Path testset JSONL tujuan |
| `--testset-size` | `20` | Jumlah pasangan Q&A yang digenerate |
| `--sample-size` | otomatis: 4×`--testset-size`, dibatasi 12–200 | Jumlah chunk sumber; **faktor biaya utama** |
| `--per-document-limit` | `30` | Batas chunk per dokumen |
| `--collection` | dari `.env` | Override koleksi Qdrant |
| `--no-pipeline` | mati | Lewati capture responses (hanya menulis testset) |
| `--responses` | `<output>.responses.json` | Path sidecar responses |
| `--dataset-version` | `v1` | Nilai `metadata.dataset_version` |
| `--seed` | `42` | Seed sampling chunk |
| `--min-interval`, `--jitter`, `--max-retries`, `--backoff` | `0.3`, `0.15`, `6`, `2.0` | Kontrol pacing/retry OpenRouter (tidak dibaca dari `.env`) |
| `-v`/`--verbose`, `-q`/`--quiet` | normal | Tingkat detail log console (juga tersedia pada seluruh subcommand `ragas-eval` dan diteruskan oleh `sweep`) |

Metadata yang diisi generator: `question_type` dari jenis synthesizer RAGAS
(`single_hop` → `simple`, `multi_hop` → `multi_doc`), `answerable: true`,
`source_doc_ids` dari dokumen asal reference context, `author: "ragas"`, dan
`dataset_version`. Jika pipeline gagal atau retrieval mengembalikan nol konteks, sampel
ditandai lewat `metadata.pipeline_failure`; konteksnya tidak dipalsukan.

#### Progress saat generasi

RAGAS mencetak progress bar `tqdm` sendiri: satu bar per langkah transform
(`Extracting ...`, `Embedding ...`, dst.), lalu `Generating Scenarios` dan
`Generating Samples`. Total pada bar `Generating Samples` sama dengan
`--testset-size`, jadi bar itu menunjukkan berapa sampel yang sudah selesai.

Pada console yang menangkap output (bukan TTY), bar `tqdm` bisa kolaps menjadi satu
angka saja. Karena itu CLI juga menulis baris log biasa: satu baris saat generasi mulai,
satu baris `still running (elapsed ...)` setiap 20 detik, dan satu baris ringkasan
jumlah sampel serta durasi saat selesai.

#### Biaya dan waktu

Waktu generasi ditentukan oleh `--sample-size`, **bukan** `--testset-size`. Saat analisis,
RAGAS menjalankan beberapa panggilan LLM per chunk sumber: `HeadlinesExtractor` dan
`SummaryExtractor` per dokumen, lalu `CustomNodeFilter`, `ThemesExtractor`, dan
`NERExtractor` per chunk. Artinya 200 chunk bisa berarti ratusan hingga sekitar seribu
panggilan LLM, berapa pun `--testset-size`-nya.

Kalau `--sample-size` tidak diisi, nilainya diskalakan dari `--testset-size` (4×, minimal
12, maksimal 200). Untuk testset kecil, misalnya 2 sampel, cukup:

```bash
uv run ragas-eval build-dataset --output testset.jsonl --testset-size 2 --sample-size 5
```

CLI juga menulis peringatan bila jumlah chunk jauh melebihi kebutuhan testset. Setelan
`RAGAS_LLM_REASONING_ENABLED=false` kini juga berlaku untuk LLM generator, sehingga token
reasoning tidak ikut terbuang saat membuat testset.

### evaluate

```bash
# Fixture mode — memakai file responses atau laporan .json yang sudah tersimpan
uv run ragas-eval evaluate --dataset testset.jsonl --mode fixture --fixture testset.responses.json

# Passage Recall saja (0 biaya judge; jika --mode fixture, tidak perlu API key sama sekali)
uv run ragas-eval evaluate --dataset testset.jsonl --mode fixture --fixture report.json --metrics passage_recall

# Passage Recall live (hanya retrieval tanpa response LLM / judge LLM)
uv run ragas-eval evaluate --dataset testset.jsonl --mode live --metrics passage_recall

# Live mode — menjalankan pipeline untuk setiap pertanyaan
uv run ragas-eval evaluate --dataset testset.jsonl --mode live

# Override strategi dan kedalaman retrieval
uv run ragas-eval evaluate --dataset testset.jsonl --mode live --strategy rrf --top-k 8

# Melanjutkan evaluasi yang terhenti (Ctrl+C atau saldo OpenRouter habis)
uv run ragas-eval evaluate --dataset testset.jsonl --mode live --resume src/eval/reports/<dataset>/<strategy>/<run>.checkpoint.jsonl
```

| Flag | Default | Keterangan |
|---|---|---|
| `--dataset` | *(wajib)* | Path testset JSONL |
| `--mode` | `fixture` | `fixture` (butuh `--fixture`) atau `live` |
| `--fixture` | — | Responses JSON `{id: {response, retrieved_contexts}}` atau laporan `.json` yang sudah ada |
| `--run-name` | `YYYYMMDD_HHMMSS_<dataset>` | Nama dasar file laporan |
| `--resume` | — | Path `.checkpoint.jsonl` atau laporan `.json` untuk melanjutkan run yang terhenti / mengulang sampel `failures.pipeline` |
| `--output-dir` | `src/eval/reports/<dataset>/<strategy>` | Direktori laporan (otomatis membuat subfolder nama dataset & strategi saat memakai root `src/eval/reports`) |
| `--concurrency` | `4` | Jumlah sampel yang diproses dan dinilai secara paralel (`1` untuk sekuensial ketat) |
| `--metrics` | `all` jika OCR cache ada, selain itu `ragas` | Pilih metrik: `faithfulness`, `context_recall`, `factual_correctness`, `passage_recall`, `citation_validity`, `citation_recall`, `citation_precision`, `citation_f1`, `alce_citation_recall`, `alce_citation_precision`, `alce_citation_f1`, `ragas`, `all`, `citation`, `citation_entailment` |
| `--ocr-cache` | `data/processed/ocr_cache` | Direktori cache OCR untuk menghitung `passage_recall` |
| `--corpus` | — | Opsional: `corpus.json` untuk membatasi `document_id` yang dimuat dari OCR cache |
| `--formats` | `json` | Format output yang ditulis: `json`, `csv`, `markdown`, `all` (`json` selalu ditulis) |
| `--strategy` | dari `.env` | Override `RETRIEVAL_STRATEGY` untuk run ini |
| `--top-k` | dari `.env` | Override `RETRIEVAL_TOP_K` |
| `--min-interval`, `--jitter`, `--max-retries`, `--backoff` | `0.3`, `0.15`, `6`, `2.0` | Kontrol pacing/retry OpenRouter (tidak dibaca dari `.env`) |
| `-v`/`--verbose`, `-q`/`--quiet` | normal | Tingkat detail log console (juga tersedia pada seluruh subcommand `ragas-eval` dan diteruskan oleh `sweep`) |

`--strategy` dan `--top-k` di-set sebelum konfigurasi aplikasi dibaca, jadi keduanya benar-benar
mengubah retrieval untuk run tersebut.

Evaluasi diproses **per sampel secara paralel terikat (`--concurrency`)** sambil menjaga urutan asli
dataset pada laporan akhir, lengkap dengan checkpoint append-only (`<run>.checkpoint.jsonl`) yang
di-`flush()` setelah tiap tahap berhasil, serta penulisan laporan `.json`/`.csv`/`.md` secara
*atomic*. Jika OpenRouter mengembalikan HTTP `402` atau `403` (saldo/limit key habis), proses
langsung berhenti tanpa mengirim sisa sampel (*fail-fast*) dan menulis laporan parsial
(`status: "insufficient_credits"`).
Tekan `Ctrl+C` satu kali untuk berhenti rapi dan menulis laporan parsial (`status: "interrupted"`),
atau tekan `Ctrl+C` kedua kalinya untuk keluar paksa (sampel selesai tetap aman di checkpoint).
File `.checkpoint.jsonl` dihapus otomatis setelah seluruh sampel tuntas.

### compare

Menggabungkan beberapa laporan evaluasi yang sudah ada menjadi satu perbandingan:

```bash
uv run ragas-eval compare src/eval/reports/*/*/*_similarity.json src/eval/reports/*/*/*_rrf.json
```

| Flag | Default | Keterangan |
|---|---|---|
| `reports` | *(wajib)* | Satu atau lebih file laporan `.json` |
| `--output-dir` | `src/eval/reports/<dataset>` | Direktori output perbandingan (disimpan langsung di folder dataset tanpa subfolder strategi) |
| `--name` | `comparison_<timestamp>` | Nama dasar file perbandingan |
| `--formats` | `json` | Format output yang ditulis: `json`, `csv`, `markdown`, `all` (`json` selalu ditulis) |

Laporan dikelompokkan per dataset, lalu per strategi. Jika satu strategi punya beberapa run,
run dengan `started_at` terbaru yang dipakai. Baseline delta adalah strategi pertama yang ada
di urutan `similarity`, `rrf`, `reranker`.

### sweep

Menjalankan `evaluate --mode live` untuk setiap strategi, lalu otomatis membandingkan hasilnya:

```bash
uv run ragas-eval sweep --dataset testset.jsonl
uv run ragas-eval sweep --dataset testset.jsonl --strategies similarity rrf
```

| Flag | Default | Keterangan |
|---|---|---|
| `--dataset` | *(wajib)* | Path testset JSONL |
| `--strategies` | `similarity rrf reranker` | Strategi yang diuji |
| `--output-dir` | `src/eval/reports/<dataset>` | Direktori laporan & perbandingan (laporan tiap strategi di `<dataset>/<strategy>/`, perbandingan di `<dataset>/`) |
| `--concurrency` | `4` | Jumlah sampel paralel per strategi (diteruskan ke setiap subprocess `evaluate`) |
| `--metrics`, `--ocr-cache`, `--corpus`, `--formats` | ikut `evaluate` | Diteruskan ke setiap subprocess `evaluate` (mis. `--metrics passage_recall`, `--formats all`) |
| `--name` | `comparison_<timestamp>` | Nama dasar file perbandingan |

Setiap strategi berjalan di **proses terpisah** dengan environment `RETRIEVAL_STRATEGY` yang
berbeda. Ini diperlukan karena konfigurasi retrieval di-cache saat aplikasi mulai; menggantinya
di dalam satu proses akan diam-diam memakai strategi pertama.

---

## Artefak Output

Secara default setiap `evaluate` (serta `compare` dan `sweep`) hanya menulis file **`.json`** ke `--output-dir` (secara default ke subfolder nama dataset dan strategi `src/eval/reports/<dataset>/<strategy>/`). Tambahkan `--formats csv`, `--formats markdown`, atau `--formats all` bila ingin menghasilkan `.csv` dan/atau `.md`:

```text
src/eval/reports/testset/reranker/20260716_103042_testset.json
src/eval/reports/testset/reranker/20260716_103042_testset.csv   # dengan --formats csv / all
src/eval/reports/testset/reranker/20260716_103042_testset.md    # dengan --formats markdown / all
```

- **`.json`** — laporan lengkap dan machine-readable (schema di bawah)
- **`.csv`** — satu baris per sampel, siap dibuka di spreadsheet atau `pandas`
- **`.md`** — ringkasan agregat, breakdown per metadata, dan tabel skor per sampel

Skema laporan JSON:

```json
{
  "schema_version": 1,
  "run": {
    "name": "20260716_103042_testset",
    "started_at": "2026-07-16T10:30:42+00:00",
    "duration_seconds": 45.4,
    "mode": "fixture",
    "dataset": { "name": "testset.jsonl", "path": "...", "sample_count": 2 },
    "retrieval": { "strategy": "reranker", "top_k": 10 },
    "models": { "judge": "deepseek/deepseek-v4-flash:exacto", "embedding": "qwen/qwen3-embedding-8b:nitro", "pipeline": "deepseek/deepseek-v4-flash:exacto" }
  },
  "aggregate": {
    "sample_count": 2,
    "metrics": {
      "faithfulness": { "mean": 0.5, "scored": 2 }
    }
  },
  "breakdown": {
    "question_type": {
      "multi_doc": { "sample_count": 1, "metrics": { "faithfulness": { "mean": 1.0, "scored": 1 } } }
    }
  },
  "usage": { "chat_requests": 14, "embedding_requests": 0, "request_count": 14, "prompt_tokens": 9938, "completion_tokens": 19846, "total_tokens": 29784, "cost_usd": 0.0257 },
  "samples": [
    {
      "id": "q_001",
      "user_input": "syarat daftar sidang skripsi apa aja?",
      "reference": "...",
      "response": "...",
      "retrieved_context_count": 1,
      "scores": { "faithfulness": 1.0 },
      "failures": {},
      "metadata": { "topic": "skripsi", "question_type": "multi_doc", "answerable": true }
    }
  ],
  "artifacts": { "json": "...", "csv": "...", "markdown": "..." }
}
```

Breakdown yang tersedia: `question_type`, `topic`, `answerable`, `dataset_version`, dan
`source_doc_version`. Kolom CSV mencakup `id`, `user_input`, metadata terpilih, jumlah
context, panjang response, semua metrik, dan `failed_metrics`.

`usage.cost_usd` mencakup panggilan judge dan embedding. Response generation dan query
rewrite ikut terhitung tokennya (`chat_requests`, `total_tokens`), tetapi biaya dolarnya tidak
dilaporkan karena klien LangChain tidak menyertakan field biaya.

`compare` dan `sweep` menulis `comparison_<timestamp>.json`, `.csv` (format panjang:
`dataset, sample_count, strategy, metric, mean, scored, best`), dan `.md` (tabel perbandingan
plus delta terhadap baseline) langsung di `src/eval/reports/<dataset>/` (atau di `src/eval/reports/`
bila membandingkan lebih dari satu dataset).

---

## Membandingkan Strategi Retrieval

Cara tercepat adalah `sweep`. Proses ini menjalankan seluruh pipeline secara live untuk tiap
strategi, jadi pastikan Qdrant berjalan dan dokumen sudah diindeks.

```bash
uv run ragas-eval sweep --dataset testset.jsonl
```

Hasilnya berupa tabel seperti:

```text
## testset.jsonl (7 samples)

| metric | similarity | rrf | reranker | best |
| --- | --- | --- | --- | --- |
| context_recall | 0.5200 | 0.6800 | 0.7000 | reranker |
| factual_correctness(mode=f1) | 0.6100 | 0.7000 | 0.7400 | reranker |
| faithfulness | 0.7100 | 0.8000 | 0.8200 | reranker |
```

`context_recall` paling langsung mencerminkan kualitas retrieval; `faithfulness` dan
`factual_correctness` menunjukkan efeknya pada jawaban.

Kalau laporan untuk tiap strategi sudah ada (misalnya dijalankan manual dengan
`--strategy`), cukup jalankan `compare`:

```bash
uv run ragas-eval evaluate --dataset testset.jsonl --mode live --strategy similarity
uv run ragas-eval evaluate --dataset testset.jsonl --mode live --strategy rrf
uv run ragas-eval compare src/eval/reports/*/*/*.json
```

Agar perbandingan adil, gunakan testset, `top_k`, dan model judge yang sama untuk semua
strategi. Semua nilai ini tercatat di laporan pada field `run`, dan `compare` menulis
peringatan pada laporan perbandingan bila antar-strategi ada perbedaan `top_k` atau model
judge.

### Perbandingan chunking dengan passage Recall@10

`scripts/compare_chunking_recall.py` membandingkan snapshot indeks karakter dengan
indeks token yang dibangun dari OCR cache yang sama. Pengukuran memakai span sumber
kutipan referensi yang tetap, karena `chunk_id` berubah setelah rechunking.
Recall@10 dihitung pada 10 seed sebelum ekspansi ±1; cakupan setelah ekspansi
dilaporkan terpisah. Query yang kutipannya tidak seluruhnya dapat diverifikasi
dikecualikan dan dicantumkan dalam laporan, tanpa mengurangi denominator parsial.

Persiapan lokal: `uv run --no-sync python -m scripts.compare_chunking_recall`.
Tambahkan `--run` untuk memanggil API embedding/reranker dan menghasilkan
`experiments/archive/2026-11_chunking/chunking_recall_comparison.md`. Lihat laporan tersebut untuk metode,
fingerprint corpus/dataset, hasil per query, volume token, dan batas generalisasi.
Run ini tidak memanggil judge RAGAS atau mengubah indeks aktif. Checkpoint lokal
berada di `.tmp_probe/chunking_comparison/`; panggilan API tetap dapat berbayar.

---

## Evaluasi Sitasi

Evaluasi sitasi bersifat **opt-in** (berjalan di jalur single-turn `evaluate`/`compare`/`sweep` maupun multi-turn `evaluate-multiturn`/`compare-multiturn`/`sweep-multiturn`) untuk mengukur kualitas atribusi marker sitasi inline (`[1]`, `[2]`, ...) tanpa mengubah biaya default run RAGAS lama.

Metodologi menggabungkan:
1. **Qian et al. (2024), *On the Capacity of Citation Generation by Large Language Models* (`arXiv:2410.11217v1`)**:
   - `citation_recall` (*Lenient Recall*): statement tanpa sitasi yang tidak di-entail gabungan seluruh konteks (`concat(C_all)`) — seperti kalimat transisi atau aturan *Course Code Reference* — dikecualikan dari penyebut Recall.
   - `citation_precision` (*Comprehensive Precision*): sitasi $c_{ij}$ relevan jika mendukung $s_i$ sendiri ($\phi(c_{ij}, s_i) = 1$) atau bersama subset sitasi lain yang belum mendukung $s_i$ menjadi mendukung $s_i$.
   - `citation_f1`: harmonic mean dari `citation_recall` dan `citation_precision`.
2. **ALCE Strict Baseline (Gao et al., 2023)**: `alce_citation_recall`, `alce_citation_precision`, dan `alce_citation_f1` dihitung dari matriks entailment $\phi$ yang sama (0 biaya tambahan) agar trade-off *conciseness* vs *comprehensiveness* terlihat berdampingan.
3. **Verdict 3-Kelas AttrScore (Yue et al., 2023)**: setiap cek entailment mengembalikan `supported`, `unsupported`, atau `contradicted` beserta alasan singkat, menghasilkan `contradiction_rate` pada level statement maupun pasangan sitasi.
4. **Cek Struktural Deterministik (`citation_validity`, 0 biaya API)**: memverifikasi apakah seluruh marker `[k]` berada pada rentang `1..len(retrieved_contexts)` dan mendeteksi sitasi halusinasi saat konteks kosong atau `answerable: false`.

Segmentasi respons bersifat deterministik dan sadar Markdown/Bahasa Indonesia: melindungi singkatan & angka akademik (`SITU 2.0`, `s.d.`, `No.`, `S.T.`, `3.50`), mengelompokkan daftar bullet yang hanya menaruh sitasi di akhir blok (sesuai aturan prompt PASsistant), serta menjaga kalimat prosa terpisah agar *missing inline citation* tetap terukur.

Laporan `.json` menyimpan skor macro per sampel/turn di `scores` (otomatis masuk `compare`/`sweep` & CSV), ringkasan **dataset-level micro** (sesuai definisi paper) dan distribusi 3-kelas di `aggregate.citation_summary` (ikut dirender di `.md` dan console), serta trace per statement/sitasi di `citation_audit`.

```bash
# Cek validitas ID sitasi deterministik (0 biaya API, offline tanpa API key) pada laporan lama
uv run ragas-eval evaluate \
  --dataset testset.jsonl --mode fixture --fixture report_lama.json \
  --metrics citation_validity --formats all

# Evaluasi sitasi penuh (Qian + ALCE + AttrScore + validity) dari laporan lama tanpa jalankan Qdrant
uv run ragas-eval evaluate \
  --dataset testset.jsonl --mode fixture --fixture report_lama.json \
  --metrics citation --formats all

# Gabungkan RAGAS + passage_recall + sitasi sekaligus (single-turn atau multi-turn)
uv run ragas-eval evaluate-multiturn \
  --dataset multiturn.jsonl --mode live --metrics all citation --formats all
```

---

## Evaluasi Multi-Turn

Evaluasi multi-turn menjalankan percakapan *scripted* secara berurutan dalam satu sesi melalui
subcommand terpisah di `ragas-eval` (`validate-multiturn`, `evaluate-multiturn`,
`compare-multiturn`, `sweep-multiturn`), sehingga seluruh jalur single-turn tetap tidak berubah.

### Format Testset Multi-Turn

Satu baris JSONL mewakili **satu percakapan** (`ConversationSample`) dengan daftar `turns`:

```jsonl
{"id":"mt_001","turns":[{"user_input":"Halo, saya mau tanya soal cuti kuliah.","metadata":{"turn_type":"greeting"}},{"user_input":"Berapa batas minimal dan maksimal cuti akademik di FT Unpas?","reference":"Cuti akademik minimal 1 tahun akademik dan maksimal 2 tahun akademik.","reference_contexts":["a. Cuti akademik, minimal satu tahun akademik dan maksimal 2 tahun akademik"],"metadata":{"turn_type":"initial","answerable":true,"source_doc_ids":["80842d70-1d93-4a95-9f4f-556a27c0f290"]}},{"user_input":"Kapan jadwal pengurusannya?","standalone_query":"Kapan masa pengurusan cuti akademik di FT Unpas?","reference":"Masa pengurusan cuti akademik adalah 1 Juli hingga 30 September.","reference_contexts":["d. Masa pengurusan cuti akademik adalah 1 Juli - 30 September"],"metadata":{"turn_type":"follow_up","answerable":true,"source_doc_ids":["80842d70-1d93-4a95-9f4f-556a27c0f290"]}}],"reference":"Mahasiswa memahami durasi dan jadwal pengurusan cuti akademik.","reference_topics":["cuti akademik"],"metadata":{"category":"follow_up","topic":"cuti_akademik","author":"passistant","dataset_version":"v1"}}
```

Aturan validasi ketat (`validate-multiturn`):

- `id` wajib unik dan non-kosong; `turns` wajib berisi minimal satu turn.
- Setiap turn wajib memiliki `user_input`.
- **Turn `answerable: false` wajib memiliki `reference`** berisi jawaban abstention/fallback yang diharapkan. Kombinasi `answerable: false` dengan `reference` kosong ditolak oleh validator.
- **`reference` hanya boleh kosong** pada turn yang ditandai secara eksplisit sebagai non-evaluatif (`metadata.turn_type` bernilai `"greeting"`, `"clarification"`, atau `"chitchat"`, atau `metadata.evaluate_rag: false` dengan `answerable` bukan `false`). Turn non-evaluatif tetap masuk transkrip `MultiTurnSample`, sedangkan metrik RAG per-turn dicatat sebagai `skipped`.
- `standalone_query` (opsional per turn): pertanyaan mandiri ground-truth yang dipakai sebagai `user_input` judge RAGAS per-turn. Bila tidak diisi pada turn ke-2 dan seterusnya, evaluator otomatis menyusun konteks dari maks 3 turn sebelumnya (6 pesan `User`/`Assistant`, selaras dengan `_HISTORY_LIMIT` di `RouterNode` dan `RetrievalNode`). Evaluator tidak pernah memakai `resolved_query` milik sistem sebagai `user_input` judge agar kesalahan query rewrite tetap terukur.
- `reference` (opsional per percakapan) dan `reference_topics` (opsional per percakapan) dipakai oleh metrik conversation-level `MultiTurnSample`.

Contoh dataset multi-turn terverifikasi terhadap OCR cache lokal tersedia di
`tests/fixtures/eval/multiturn_sample_v1.jsonl` beserta fixture responsnya di
`tests/fixtures/eval/multiturn_sample_v1.responses.json`.

### Mode Eksekusi & Sumber Fixture

- **`--mode live`**: menjalankan workflow LangGraph penuh (`PASsistantAgent`: `RouterNode` → `RetrievalNode` dengan `JevFollowUpClassifier`, query rewrite, dan carry-forward `previous_evidence` → `ResponseNode` / `fallback_response`) dengan `InMemorySaver` terisolasi per percakapan. Percakapan diparalelkan sesuai `--concurrency`, sementara turn di dalam satu percakapan selalu dijalankan berurutan. Jika turn ke-$t$ mengalami kegagalan pipeline, eksekusi turn $t+1 \dots N$ pada percakapan tersebut langsung dihentikan dengan alasan `"Skipped due to upstream turn pipeline failure"`; turn $1 \dots t-1$ yang sudah selesai tetap dinilai skor per-turn-nya, sedangkan metrik conversation-level dicatat gagal `"Skipped due to pipeline failure"`.
- **`--mode fixture`**: mendukung tiga format input melalui `--fixture`:
  1. Fixture JSON multi-turn (`{"conv_id": {"turns": [{"response": "...", "retrieved_contexts": [...]}]}}` atau shorthand list turn per ID).
  2. Laporan evaluasi multi-turn `.json` hasil run sebelumnya (`evaluation_type: "multi_turn"`).
  3. File `turns.jsonl` hasil `scripts/rag_evaluation.py capture` (dikelompokkan per `id`, diurutkan per `turn`, dengan verifikasi kecocokan teks `question` terhadap `user_input` dataset).

### Metrik Multi-Turn, `skipped`, & Catatan Interpretasi

| Lapisan | Metrik | Keterangan |
|---|---|---|
| Per-turn RAG | `faithfulness`, `context_recall`, `factual_correctness` (`mode=f1`), `passage_recall` | Dijalankan pada turn evaluatif; shortcut `--metrics ragas_turn` |
| Conversation-level (`MultiTurnSample`) | `agent_goal_accuracy`, `agent_goal_accuracy_with_ref`, `agent_goal_accuracy_without_ref`, `topic_adherence` (`mode=f1`) | `agent_goal_accuracy` otomatis memakai `WithReference` bila `reference` percakapan ada dan `WithoutReference` bila kosong (mencatat `goal_accuracy_mode`); shortcut `--metrics ragas_conversation` |

Shortcut gabungan: `--metrics ragas` (`ragas_turn` + `ragas_conversation`) dan `--metrics all`
(`ragas` + `passage_recall`, default bila OCR cache tersedia).

- **Akuntansi `scored`, `skipped`, dan `failed` terpisah**: setiap metrik di laporan JSON/Markdown melaporkan `{mean, scored, skipped, failed}`. Seluruh metrik yang diminta lewat `--metrics` — termasuk `topic_adherence(mode=f1)` bila `reference_topics` kosong di seluruh dataset — tetap tampil di laporan dengan `mean: null, scored: 0, skipped: N, failed: 0`.
- **Agregasi Macro vs Micro**: laporan menyimpan `turn_metrics_macro` (rata-rata per percakapan dulu lalu antar percakapan; menjadi metrik utama di `compare-multiturn` agar setiap percakapan berbobot sama) dan `turn_metrics_micro` (rata-rata atas seluruh turn yang dinilai), ditambah breakdown percakapan (`category`, `topic`, `dataset_version`) dan breakdown turn (`turn_index`, `turn_type`, `answerable`).
- **Catatan interpretasi slice `answerable: false`**: untuk pertanyaan tidak terjawab (`answerable: false`), **metrik utama keberhasilan abstention adalah `factual_correctness`**, yang selalu memiliki denominator penuh karena `reference` wajib ada. `faithfulness` bukan indikator utama abstention karena secara matematis di RAGAS memerlukan `retrieved_contexts` non-kosong; saat sistem menjawab lewat fallback/`general_chat` dengan 0 konteks, `faithfulness` dicatat sebagai `skipped` (tidak dikirim ke judge agar tidak menghasilkan `NaN` semu). Hal yang sama berlaku bila turn `answerable: true` menghasilkan 0 konteks (`skipped: "No retrieved contexts"`), sementara kegagalan retrieval/jawaban tetap tercermin pada `context_recall`, `passage_recall`, dan `factual_correctness`.

### Contoh Perintah Multi-Turn

```bash
# Validasi dataset dan lihat statistik + estimasi skip
uv run ragas-eval validate-multiturn --dataset tests/fixtures/eval/multiturn_sample_v1.jsonl

# Fixture mode deterministik (passage_recall saja, 0 biaya API)
uv run ragas-eval evaluate-multiturn \
  --dataset tests/fixtures/eval/multiturn_sample_v1.jsonl \
  --mode fixture \
  --fixture tests/fixtures/eval/multiturn_sample_v1.responses.json \
  --metrics passage_recall --formats all

# Live mode penuh (LangGraph per sesi + RAGAS per-turn & MultiTurnSample)
uv run ragas-eval evaluate-multiturn \
  --dataset tests/fixtures/eval/multiturn_sample_v1.jsonl \
  --mode live --formats all

# Melanjutkan run terhenti atau mengulang turn yang gagal judge tanpa menagih ulang turn selesai
uv run ragas-eval evaluate-multiturn \
  --dataset tests/fixtures/eval/multiturn_sample_v1.jsonl \
  --mode live --resume src/eval/reports/<dataset>/<strategy>/<run>.checkpoint.jsonl

# Sweep & perbandingan lintas strategi retrieval
uv run ragas-eval sweep-multiturn --dataset tests/fixtures/eval/multiturn_sample_v1.jsonl --formats all
uv run ragas-eval compare-multiturn report_sim.json report_rrf.json report_reranker.json --formats all
```

---

## Environment Variables

| Variable | Default | Keterangan |
|---|---|---|
| `OPENAI_API_KEY` | — | Kunci OpenRouter yang dibaca aplikasi; **wajib** untuk `--mode live` dan `build-dataset` |
| `OPENAI_BASE_URL` | `https://openrouter.ai/api/v1` | Base URL OpenRouter |
| `EMBEDDING_PROVIDER` | `deepinfra` | Endpoint provider OpenRouter untuk embedding |
| `LLM_PROVIDER` | — | Batasi model utama ke endpoint provider OpenRouter tertentu (mis. `baidu/fp8`), dipisah koma; kosong memakai routing bawaan |
| `QUERY_REWRITE_PROVIDER` | — | Batasi model query-rewrite ke endpoint provider-nya sendiri; kosong memakai routing bawaan |
| `RAGAS_LLM_MODEL` | `LLM_MODEL` | Model judge RAGAS |
| `CITATION_LLM_MODEL` | `RAGAS_LLM_MODEL` → `LLM_MODEL` | Override opsional model judge khusus entailment sitasi |
| `RAGAS_EMBEDDING_MODEL` | `EMBEDDING_MODEL` | Model embedding untuk metrik yang butuh embedding |
| `RAGAS_LLM_PROVIDER` | ikut `LLM_PROVIDER` | Override provider OpenRouter untuk judge & generator RAGAS |
| `RAGAS_EMBEDDING_PROVIDER` | ikut `EMBEDDING_PROVIDER` | Override provider OpenRouter untuk embedding RAGAS |
| `RAGAS_LLM_REASONING_*` | ikut `LLM_REASONING_*` | Kontrol reasoning khusus judge |
| `RETRIEVAL_STRATEGY` | `similarity` | `similarity`, `rrf`, atau `reranker` |
| `RETRIEVAL_TOP_K` | `5` | Batas chunk utama per pertanyaan; mode reranker juga menambahkan chunk tetangga ±1 sebagai konteks evaluasi |
| `RETRIEVAL_MAX_QUERY_VARIANTS` | `2` | Jumlah varian query per turn |
| `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION_NAME` | — | Sumber chunk untuk live mode dan build-dataset |

> Live mode menjalankan response generation lewat LLM aplikasi, yang membaca `OPENAI_API_KEY`.
> Mengisi hanya `OPENROUTER_API_KEY` tidak cukup: evaluasi live akan berhenti dengan pesan jelas
> daripada menilai jawaban fallback.

> RAGAS memakai endpoint provider yang sama dengan pipeline. `RAGAS_LLM_PROVIDER` kosong
> berarti ikut `LLM_PROVIDER`, dan `RAGAS_EMBEDDING_PROVIDER` kosong berarti ikut
> `EMBEDDING_PROVIDER`. Isi salah satunya hanya kalau evaluasi memang perlu provider berbeda.

---

## Struktur Kode

```text
src/eval/
├── __init__.py          # Memasang shim kompatibilitas RAGAS
├── __main__.py          # Entry point `python -m src.eval`
├── _compat.py           # Shim impor langchain-community
├── models.py            # Tipe data testset, hasil, config, run context
├── dataset.py           # Baca/validasi/tulis JSONL + statistik
├── checkpoint.py        # Checkpoint append-only JSONL dan pemulihan --resume
├── citation_eval.py     # Evaluasi sitasi (Qian 2410.11217v1, ALCE, AttrScore, validity)
├── citations.py         # Verifikasi kutipan reference_contexts terhadap korpus Qdrant
├── retrieval_recall.py  # Perhitungan deterministic passage recall berbasis span OCR
├── progress.py          # Logging progres [i/n] dan heartbeat generasi testset
├── console.py           # Tampilan Rich console, live progress bar, diagnostik, dan noise control logging
├── generate.py          # Sampling chunk + generate testset + sidecar responses
├── openrouter.py        # Transport OpenRouter + adaptor LLM/embedding RAGAS
├── pipeline.py          # Jalankan pipeline live atau baca file responses
├── evaluate.py          # Tiga metrik RAGAS + scoring
├── reporting.py         # Tulis laporan JSON/CSV/Markdown
├── compare.py           # Perbandingan laporan + sweep strategi
├── cli.py               # CLI `python -m src.eval`
└── multiturn/           # Paket evaluasi multi-turn (per-turn RAG + MultiTurnSample)
    ├── models.py        # Tipe ConversationSample/TurnSample, metrik & resolver
    ├── dataset.py       # Validasi ketat JSONL multi-turn & statistik skip
    ├── pipeline.py      # MultiTurnLivePipeline (LangGraph) & fixture loader (JSON/report/turns.jsonl)
    ├── checkpoint.py    # Checkpoint per percakapan & --resume parsial
    ├── evaluate.py      # Scoring per-turn RAG + MultiTurnSample (agent_goal_accuracy, topic_adherence)
    ├── reporting.py     # Laporan JSON/CSV/Markdown (macro/micro, scored/skipped/failed, breakdowns)
    └── compare.py       # Perbandingan strategi & sweep multi-turn
```

Tes unit ada di `tests/unit/eval/`.

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'ragas'`

Dependensi eval belum terpasang:

```bash
uv sync --extra eval
```

Pastikan menjalankan perintah lewat `uv run` atau dengan virtualenv aktif.

### `ModuleNotFoundError: No module named 'langchain_community.chat_models.vertexai'`

Ini penyebab `src/eval/_compat.py` ada. Impor paket `src.eval` (misalnya lewat
`python -m src.eval`) sebelum RAGAS, atau hapus shim ini setelah RAGAS dan
langchain-community selaras kembali.

### Field wajib hilang saat validasi

Testset harus memakai skema saat ini: `id`, `user_input`, `reference`,
`reference_contexts`, dan `metadata`. File dengan field lama
(`question`/`ground_truth`/`contexts`) tidak didukung dan akan gagal validasi; tulis ulang
dalam skema baru.

### `Fixture mode needs a response per sample`

Setiap `id` di testset harus ada di file `--fixture`. Jalankan `build-dataset` atau
`evaluate --mode live` untuk menghasilkannya.

### Beberapa metrik bernilai `null`

Valid untuk kasus tertentu: jawaban kosong, judge gagal mem-parse output, atau tidak ada
statement yang bisa diekstrak. Nilai `null` tidak dihitung dalam `mean`; detailnya ada di
`samples[].failures` pada laporan JSON.

### `uv sync` gagal dengan `Access is denied`

File `.exe` di `.venv/Scripts/` sedang dipakai proses lain (biasanya server API). Hentikan
proses tersebut, lalu ulangi.

### Proses terasa hang atau kredit habis di tengah jalan

Evaluasi menunggu balasan OpenRouter. Setiap request dibatasi pacing dan di-retry otomatis
(`--min-interval`, `--jitter`, `--max-retries`, `--backoff`). Pada `evaluate`, tekan `Ctrl+C`
sekali untuk berhenti rapi dan menyimpan laporan parsial + `.checkpoint.jsonl` (atau tekan `Ctrl+C`
kedua kali untuk keluar paksa). Jika kredit OpenRouter habis (HTTP `402`), run otomatis berhenti
segera dan menyimpan progres yang sudah berhasil. Setelah siap, lanjutkan dengan perintah `--resume`
yang dicetak di ringkasan CLI.

### Live mode gagal / tidak menemukan konteks

Pastikan Qdrant berjalan dan koleksi berisi dokumen:

```bash
curl http://localhost:6333/collections
```

Cek juga `QDRANT_COLLECTION_NAME` dan `RETRIEVAL_TOP_K` di `.env`.
