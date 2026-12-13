# Evaluasi RAG Bab V

Paket ini menyiapkan data dan rekaman untuk mengisi `b5-evaluasi.tex`. Pertanyaan dan rujukan contoh ditulis oleh Codex dari PDF lokal pada 29 November 2026. Semua perintah PowerShell di bawah dijalankan dari akar repo.

| Berkas | Isi | Pemakaian |
|---|---|---|
| [development.jsonl](development.jsonl) | 3 pertanyaan, satu per kategori | Uji prosedur atau pilih parameter |
| [final.jsonl](final.jsonl) | 6 pertanyaan, dua per kategori | Calon set akhir. Bekukan setelah verifikasi rujukan |
| [scenarios.jsonl](scenarios.jsonl) | 6 percakapan, 9 giliran | U-03 dan U-04. Tiap kasus memiliki urutan masukan dan kriteria lulus |
| [corpus.json](corpus.json) | Identitas, edisi yang tersedia, lokasi lokal, SHA-256 PDF dan teks OCR, jumlah dan status halaman | Inventaris sumber dan pemeriksaan indeks |
| [review.md](review.md) | Lembar pelaksanaan, pemeriksaan sitasi, keputusan skenario dan rekap | Disalin ke setiap direktori capture |

## Persiapan offline

Gunakan environment proyek. Bila dependency belum tersedia, instal dengan `uv sync --locked --extra eval`. Pemeriksaan berikut hanya membaca file lokal dan dapat dijalankan tanpa API key.

```powershell
uv run --offline --no-sync python -m scripts.rag_evaluation check
```

Korpus contoh mengikuti empat PDF di `.agent/assets/kb` (360 halaman). Pertanyaan utama mengambil bukti dari keempat PDF. Satu halaman berstatus OCR `empty` pada panduan akademik. Pada PDF fisik halaman 10, pemeriksaan visual menemukan hanya nomor halaman cetak iii. Catat asal publik dokumen saat menetapkan korpus penelitian. Paket menggunakan UUID dari cache OCR lokal. Indeks yang dibangun ulang dapat memakai ID lain, termasuk `kb-...`. Cocokkan SHA-256 PDF dan teks OCR sebelum memetakan ulang ID dokumen di inventaris dan data uji. Untuk memakai revisi paket di folder lain, tambahkan `--pack <folder>` sebelum `check` atau `capture`. Opsi `--ocr-cache <folder>` memilih salinan OCR.

Setiap `reference_contexts[i]` berpasangan dengan `metadata.source_refs[i]`. `pdf_page` menghitung halaman fisik PDF mulai dari 1. Karakter awal inklusif dan akhir eksklusif mengacu ke teks OCR lengkap yang disusun saat indexing. Nomor halaman tercetak bisa berbeda. Contohnya, PDF 68 panduan akademik menampilkan halaman cetak 61. Cocokkan isi rujukan, syarat, pengecualian, dan angka di PDF. Catat penilai dan keputusan di lembar pelaksanaan. Contoh telah dicocokkan dengan halaman PDF dalam sesi penyusunan dan belum mendapat penilaian manusia. Label `multi_doc` mengikuti skema evaluator dan mencakup bukti lintas bagian dalam satu dokumen.

Terdapat irisan materi dengan fixture lama. DEV-03 menggunakan aturan PRS yang juga dipakai pada d1-11 di `tests/fixtures/eval/public_beta_v1_2.jsonl`. FIN-03 menggabungkan fakta paket semester I yang muncul dalam bukti d2-02 dengan jumlah SKS dari kurikulum. Periksa riwayat pemakaian sebelum membekukan set akhir. Beri versi baru untuk perubahan data, tulis keputusan atas rujukan bermasalah, dan tetapkan jumlah pengulangan serta kriteria kelayakan sebelum melihat keluaran.

## Menjalankan secara manual saat siap memakai layanan

**Capture memanggil pipeline PASsistant dan dapat memakai saldo.** Siapkan Qdrant yang sudah terisi, layanan terkait konfigurasi aktif, dan kredensial aplikasi. Untuk satu percobaan final, jalankan blok berikut. Ganti nama direktori setiap pengulangan agar rekaman lama tetap utuh. Untuk latihan, pilih `development` dan gunakan folder lain.

```powershell
$run = "src/eval/reports/rag_evaluation/final-01"
uv run --no-sync python -m scripts.rag_evaluation capture --split final --out $run
```

Capture memeriksa kecocokan himpunan ID dokumen koleksi dengan korpus yang dibekukan sebelum mengirim pertanyaan. Jika ada ID hilang atau tambahan, pilih koleksi yang cocok atau revisi inventaris dan versi korpus agar mencakup dokumen publik yang benar-benar dipakai. Setelah cocok, capture menjalankan workflow LangGraph asli secara berurutan. Tiap kasus memperoleh sesi baru. `run.json` menyimpan daftar ID dan jumlah chunk pada indeks aktif. Gunakan hitungan itu untuk jumlah potongan dalam konfigurasi pelaksanaan. `turns.jsonl` menyimpan jawaban, status, waktu, sitasi, daftar chunk utama sebelum ekspansi, dan konteks aktual generator. `generator_context` menyimpan pula instruksi konteks dan bukti giliran sebelumnya jika digunakan. Jika workflow menjawab melalui fallback tanpa memanggil generator, kolom konteks generator kosong atau tidak ada. Kegagalan dan percobaan terputus dapat ditelusuri dari baris giliran yang sudah ditulis.

**Skenario khusus juga memanggil pipeline.** Setiap baris memulai percakapan tersendiri. Giliran pada baris yang sama memakai sesi yang sama. Referensi dan kriteria di berkas kasus hanya untuk pemeriksa.

```powershell
uv run --no-sync python -m scripts.rag_evaluation capture --split scenarios --out src/eval/reports/rag_evaluation/skenario-01
```

**Setelah capture**, hitung Passage Recall dan cakupan akhir secara lokal. Perintah ini membaca rekaman yang sudah ada.

```powershell
uv run --offline --no-sync python -m scripts.rag_passages --run $run
```

`passages.csv` berisi dua baris per pertanyaan. Keputusan `hit` atau `miss` mengikuti urutan rentang rujukan. Perhitungan memakai gabungan interval dari dokumen yang sama dan membolehkan celah spasi. Untuk chunk lama tanpa offset yang cocok, teks chunk harus ditemukan secara utuh dan unik dalam OCR sumber. Rentang ambigu yang menentukan hasil, rekaman hilang, dan tahap yang gagal disertai alasan serta skor kosong. Jika generator gagal setelah retrieval berhasil, tahap retrieval yang sudah terekam tetap dapat dinilai. Jumlah karakter merupakan total panjang teks semua chunk pada tahap itu, termasuk overlap.

**Judge RAGAS bersifat opsional dan memakai saldo OpenRouter**, termasuk dalam mode fixture. Untuk tiga metrik otomatis, periksa `eligible.jsonl` sesudah capture. Berkas ini berisi pertanyaan utama dengan jawaban yang berhasil direkam. Simpan keputusan kelayakan rujukan di `review.md`. Jika perlu menyisihkan rujukan, simpan salinan dataset judge dan alasannya. Jika semua baris gagal, lewati judge dan laporkan kegagalannya.

```powershell
uv run --no-sync ragas-eval evaluate --mode fixture --dataset "$run/eligible.jsonl" --fixture "$run/responses.json" --output-dir "$run/judge" --run-name judge-01
```

Judge membaca jawaban dan petikan dari capture yang sama. Konfigurasi pencarian dan jumlah chunk untuk Bab V berasal dari `run.json` capture. Nama, versi, model, mode, dan kegagalan penilai berasal dari lingkungan serta laporan **saat judge dijalankan**. Tanpa judge, tandai ketiga metrik RAGAS sebagai belum dinilai. Simpan artefak run di `src/eval/reports/` yang diabaikan Git.

## Mengisi placeholder Bab V

| Tabel atau bagian | Sumber untuk pengisian |
|---|---|
| Korpus, verifikasi OCR, komposisi dan riwayat data | `corpus.json`, metadata per kasus, keputusan penilai, inventaris koleksi di `run.json`. Hitung ID unik dari split final yang benar-benar dibekukan |
| Konfigurasi dan prosedur | `run.json`, manifest indexing bila ada, dan kondisi aktual pada `review.md`. Pisahkan konfigurasi saat indeks dibangun dari pengaturan aplikasi saat capture |
| Retrieval | `passages.csv` untuk dua tahap. Ambil Context Recall dari `judge/*.json → samples[].scores`. Tautkan contoh bukti hilang/ditemukan ke ID dan nomor rentang |
| Kualitas jawaban | Faithfulness dan Factual Correctness mode F1 dari laporan judge. Cocokkan klaim parsial atau tambahan dengan konteks, rujukan, dan kegagalan per ID |
| Sitasi dan N-01b | `turns.jsonl`, PDF asli, serta tiga daftar unit penilaian di `review.md`. Simpan nomor yang ditampilkan dan nomor fisik PDF masing-masing |
| Bukti tidak memadai dan percakapan | Kriteria di `scenarios.jsonl`, giliran pada `turns.jsonl`, keputusan per percakapan pada `review.md` |

Angka 282 pada pengujian perangkat lunak memiliki penyebut tersendiri. Untuk seluruh narasi hasil, cantumkan ID, jumlah kasus yang mendukung, kondisi percobaan, dan keputusan yang benar-benar tersedia.
