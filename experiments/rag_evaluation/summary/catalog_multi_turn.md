# Katalog Lengkap Dataset Multi-Turn (`MT-001`..`MT-020`)

Sumber: `datasets/multi_turn_v1.jsonl` (20 percakapan, 59 turn). Teks pertanyaan, `standalone_query`, dan kunci jawaban dipertahankan persis sama dengan batch aslinya.

## Follow-Up (8 percakapan)

### `MT-001` — Administrasi Akademik & Cuti (`pembayaran_dpp_perpanjangan`)

- **Asal:** `multiturn_20261224_051335.jsonl` (`mt_015`)
- **Topik referensi:** pembayaran dpp, perpanjangan masa studi
- **Tujuan percakapan:** Mahasiswa memahami ketentuan cicilan DPP tahun kelima, keenam, dan ketujuh bila tinggal tugas akhir vs masih ada mata kuliah, serta kanal pembayaran kasir Taman Sari dan Sevimapay.

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Kalau sudah masuk tahun kelima (perpanjangan pertama) dan tinggal tugas akhir status 0 SKS tahun I, berapa persen cicilan DPP-nya? | - | Untuk tahun kelima dengan status tugas akhir 0 SKS tahun I, cicilan I adalah 15% (Juli) dan cicilan II adalah 25% (Januari). Jika masih ada mata kuliah, DPP mengikuti tahun kedua. | Panduan Akademik 2023/2024 (hal. 66) |
| 2 | `follow_up` | `true` | Kalau di tahun keenam status 0 SKS tahun II atau tahun ketujuh tinggal tugas akhir, bagaimana cicilannya? | Berapa persen cicilan DPP tahun keenam status 0 SKS tahun II dan tahun ketujuh tinggal tugas akhir di FT Unpas? | Pada tahun keenam status 0 SKS tahun II, cicilan I 30% (Juli) dan cicilan II 50% (Januari). Pada tahun ketujuh tinggal tugas akhir, cicilan I 25% (Juli) dan cicilan II 25% (Januari). | Panduan Akademik 2023/2024 (hal. 66) |
| 3 | `follow_up` | `true` | Di mana saja pembayaran DPP itu bisa dilakukan? | Di mana dan melalui kanal apa saja pembayaran DPP Unpas dapat dilakukan? | Pembayaran DPP dilayani melalui Kasir Unpas di kampus Taman Sari (lalu lapor ke bagian keuangan FT untuk sinkronisasi dengan SITU 2.0) atau online melalui Sevimapay (Tokopedia, Shopee, Mandiri). | Panduan Akademik 2023/2024 (hal. 66) |

### `MT-002` — Administrasi Akademik & Cuti (`prosedur_cuti_dan_aktif_kembali`)

- **Asal:** `multiturn_20261224_051335.jsonl` (`mt_011`)
- **Topik referensi:** prosedur cuti akademik, pengajuan aktif kembali
- **Tujuan percakapan:** Mahasiswa mengetahui lampiran permohonan cuti ke Ketua Prodi, cara unggah bundle PDF secara online di SITU 2.0, serta prosedur dan pejabat yang terlibat saat mengajukan aktif kuliah kembali.

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Apa saja dokumen lampiran yang harus disiapkan saat mengajukan permohonan cuti akademik kepada Ketua Prodi? | - | Lampiran permohonan cuti kepada Ketua Prodi meliputi Surat Permohonan, Data Pribadi Mahasiswa, Transkip Akademik, Pertimbangan dari Dosen Wali/Konseling, dan Bukti Lunas DPP tahun sebelumnya. | Panduan Akademik 2023/2024 (hal. 88) |
| 2 | `follow_up` | `true` | Setelah dapat dokumen dari prodi, bagaimana cara pengajuan onlinenya? | Bagaimana cara mengajukan cuti akademik secara online melalui SITU 2.0 setelah dokumen diperoleh dari prodi? | Surat dan dokumen disatukan dalam satu file PDF lalu diajukan secara online melalui SITU 2.0 dengan mengklik Tambah, mengisi ajuan, dan mengunggah bundle dokumen dari prodi. | Panduan Akademik 2023/2024 (hal. 87) |
| 3 | `follow_up` | `true` | Kalau mau aktif kuliah lagi setelah cuti, SK apa yang diserahkan ke BAA dan siapa saja pejabat yang memproses? | SK apa yang diserahkan ke BAA dan siapa saja pejabat yang memproses permohonan aktif kuliah kembali setelah cuti akademik di FT Unpas? | Mahasiswa menyerahkan Surat Keputusan Rektor mengenai Cuti Akademik ke BAA. Setelah diproses BAA dan Rektor, Rektor menembuskan SK pengaktifan kembali kepada Wadek 1; mahasiswa melapor ke Wadek 1 dan Wadek 2 membawa SK Rektor tentang aktif kuliah kembali, lalu Wadek 1 meneruskan ke Ketua Prodi untuk disetujui dan didata. | Panduan Akademik 2023/2024 (hal. 89) |

### `MT-003` — Tugas Akhir & Kerja Praktek (`kerja_praktek`)

- **Asal:** `multiturn_20261223_202319.jsonl` (`mt_002`)
- **Topik referensi:** kerja praktek, kadaluarsa topik kerja praktek, seminar kerja praktek
- **Tujuan percakapan:** Mahasiswa memahami bobot dan semester Kerja Praktek (2 SKS, semester VII), batas kadaluarsa topik bila tidak aktif minimal 2 semester, serta ketentuan biaya dan jumlah minimal peserta seminar KP.

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Mata kuliah Kerja Praktek di Teknik Informatika itu berapa SKS dan masuk semester berapa? | - | Kerja Praktek (IF2100703) berbobot 2 SKS dan masuk pada semester VII. | Kurikulum 2021 (hal. 84) |
| 2 | `follow_up` | `true` | Kalau sudah bimbingan tapi nggak aktif lama, topiknya bisa kadaluarsa nggak? Berapa lama batasnya? | Berapa lama batas mahasiswa tidak aktif setelah bimbingan hingga topik Kerja Praktek dinyatakan kadaluarsa menurut Buku Panduan Akademik FT Unpas? | Bisa. Jika setelah bimbingan mahasiswa tidak aktif (tidak bimbingan dan tidak registrasi ulang ke koordinator) minimal 2 semester, topik Kerja Praktek dinyatakan kadaluarsa dan harus diganti topik baru. | Panduan Akademik 2023/2024 (hal. 82) |
| 3 | `follow_up` | `true` | Untuk seminarnya, siapa yang menanggung biayanya dan siapa yang menentukan jumlah minimal pesertanya? | Siapa yang menanggung biaya seminar Kerja Praktek dan siapa yang menentukan jumlah minimal peserta seminarnya menurut Buku Panduan Akademik FT Unpas? | Pengeluaran seminar kerja praktek dibebankan kepada mahasiswa peserta seminar sebagai wujud kontribusi positif, sedangkan jumlah minimal peserta seminar ditentukan oleh masing-masing Program Studi. | Panduan Akademik 2023/2024 (hal. 81) |

### `MT-004` — Tugas Akhir & Kerja Praktek (`tugas_akhir`)

- **Asal:** `multiturn_20261223_202319.jsonl` (`mt_001`)
- **Topik referensi:** tugas akhir, syarat pengambilan tugas akhir, sidang tugas akhir
- **Tujuan percakapan:** Mahasiswa mengetahui bobot SKS dan semester Tugas Akhir (4 SKS, semester VIII), syarat minimal kurang lebih 120 SKS untuk mengambilnya, serta alternatif pengganti sidang berupa presentasi atau LOA publisher minimal terindeks SINTA.

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Tugas Akhir di kurikulum Teknik Informatika 2021 itu bobotnya berapa SKS dan diambil di semester berapa? | - | Tugas Akhir pada kurikulum Teknik Informatika 2021 berbobot 4 SKS (IF2100805) dan diambil pada semester VIII. | Kurikulum 2021 (hal. 84) |
| 2 | `follow_up` | `true` | Kalau syarat minimal SKS lulus untuk mengambilnya berapa menurut panduan akademik? | Berapa minimal SKS yang harus diselesaikan untuk mengambil Tugas Akhir menurut Buku Panduan Akademik FT Unpas 2023/2024? | Mahasiswa yang berhak mengambil skripsi/tugas akhir adalah yang telah menyelesaikan kurang lebih 120 SKS mata kuliah, dengan catatan tiap prodi dapat memiliki persyaratan berbeda. | Panduan Akademik 2023/2024 (hal. 82) |
| 3 | `follow_up` | `true` | Terus, apakah sidangnya bisa diganti dengan cara lain? | Apakah proses sidang tugas akhir atau skripsi dapat diganti dengan cara lain menurut Buku Panduan Akademik FT Unpas 2023/2024? | Bisa. Proses sidang tugas akhir/skripsi dapat diganti dengan presentasi atau keluarnya LOA dari publisher minimal terindeks SINTA. | Panduan Akademik 2023/2024 (hal. 83) |

### `MT-005` — Perkuliahan, Ujian & Penilaian (`penilaian_dan_remedial`)

- **Asal:** `multiturn_20261224_051335.jsonl` (`mt_013`)
- **Topik referensi:** pelaporan nilai, pekan remedial
- **Tujuan percakapan:** Mahasiswa mengetahui bobot pelaporan nilai berbasis event (tugas 20%, UTS 30%, UAS 30%, keterlibatan 20%), batas nilai maksimal remedial (AB), dan kewajiban mengulang bila tetap D/E.

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Kalau prodi pakai pelaporan nilai berbasis event, berapa persen bobot tugas individu, UTS, UAS, dan keterlibatan? | - | Pada pelaporan nilai berbasis event, bobotnya adalah tugas individu 20%, UTS 30%, UAS 30%, dan keterlibatan 20%. | Panduan Akademik 2023/2024 (hal. 76) |
| 2 | `follow_up` | `true` | Kalau nilai akhir saya D di semester aktif, boleh ikut remedial nggak dan maksimal dapat nilai apa? | Apakah mahasiswa dengan nilai D pada semester aktif boleh mengikuti remedial dan berapa nilai maksimal yang bisa diperoleh di FT Unpas? | Mahasiswa yang mendapat nilai B, BC, C, D, atau E pada semester aktif dihimbau mengikuti pekan remedial, dengan nilai maksimal yang bisa diperoleh adalah AB. | Panduan Akademik 2023/2024 (hal. 73) |
| 3 | `follow_up` | `true` | Gimana kalau setelah ikut remedial nilainya masih tetap D atau E? | Apa yang terjadi jika setelah mengikuti remedial nilai mahasiswa tetap D atau E di FT Unpas? | Jika setelah mengikuti remedial nilai tetap D atau E, mahasiswa wajib mengulang mata kuliah tersebut di tahun berikutnya. | Panduan Akademik 2023/2024 (hal. 73) |

### `MT-006` — Perkuliahan, Ujian & Penilaian (`uts_uas_dan_ujian_susulan`)

- **Asal:** `multiturn_20261224_051335.jsonl` (`mt_012`)
- **Topik referensi:** perkuliahan, syarat uts dan uas, ujian susulan
- **Tujuan percakapan:** Mahasiswa memahami jumlah minggu perkuliahan (14 minggu) dan syarat pertemuan minimal UTS (5 kali), perbedaan syarat DPP/SPP UTS (50%) vs UAS (100%) dan kehadiran (75%), serta izin dan batas waktu ujian susulan.

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Satu semester itu ada berapa minggu perkuliahan, dan minimal berapa kali pertemuan supaya kelas boleh bikin UTS? | - | Satu semester terdiri atas 14 minggu perkuliahan (tidak termasuk UTS dan UAS), dan UTS dapat diselenggarakan jika jumlah pertemuan minimal 5 kali. | Panduan Akademik 2023/2024 (hal. 73, 76) |
| 2 | `follow_up` | `true` | Apa bedanya syarat pembayaran DPP dan kehadiran untuk ikut UTS dibanding UAS? | Apa perbedaan syarat pembayaran DPP/SPP dan kehadiran minimal untuk mengikuti UTS dibanding UAS di FT Unpas? | Untuk UTS, DPP/SPP minimal sudah diselesaikan 50%, sedangkan untuk UAS harus 100%. Keduanya mensyaratkan keterlibatan perkuliahan minimal 75% dari sesi yang diselenggarakan dosen kelas. | Panduan Akademik 2023/2024 (hal. 76) |
| 3 | `follow_up` | `true` | Kalau saya dirawat inap pas jadwal ujian, siapa yang memberi izin ujian susulan dan kapan paling lambat ikutnya? | Siapa yang memberi izin ujian susulan bagi mahasiswa rawat inap saat ujian dan kapan batas waktu pelaksanaannya di FT Unpas? | Ujian susulan diizinkan oleh Wakil Dekan I bagi mahasiswa yang sedang dirawat inap pada jadwal ujian (dengan surat keterangan rumah sakit) dan diikuti paling lambat 2 minggu setelah ujian berlangsung. | Panduan Akademik 2023/2024 (hal. 76, 77) |

### `MT-007` — Evaluasi, Pelanggaran & Sanksi (`evaluasi_kinerja_akademik`)

- **Asal:** `multiturn_20261223_202319.jsonl` (`mt_008`)
- **Topik referensi:** evaluasi kinerja akademik, eksekusi akhir masa studi
- **Tujuan percakapan:** Mahasiswa memahami tujuan Evaluasi Kinerja Akademik (mencegah eksekusi akhir masa studi), kriteria Tahap I–III, dan tindak lanjut berupa pemanggilan bersama orang tua serta konfirmasi komitmen.

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Apa tujuan fakultas melakukan evaluasi kinerja akademik ke mahasiswa? | - | Evaluasi kinerja akademik ditujukan untuk mencegah terjadinya eksekusi akhir masa studi. | Panduan Akademik 2023/2024 (hal. 92) |
| 2 | `follow_up` | `true` | Bagaimana kriteria IPK dan SKS pada Tahap I, Tahap II, dan Tahap III? | Apa kriteria IPK dan SKS pada Evaluasi Kinerja Akademik Tahap I, Tahap II, dan Tahap III di FT Unpas? | Tahap I (akhir tahun akademik II): IPK <= 2,0 dan SKS <= 40; Tahap II (akhir tahun IV): IPK <= 2,0 dan SKS <= 90; Tahap III (akhir tahun VI): IPK <= 2,0 dan SKS <= 130. | Panduan Akademik 2023/2024 (hal. 92) |
| 3 | `follow_up` | `true` | Terus, tindak lanjut apa yang dilakukan prodi kalau mahasiswa kena evaluasi itu? | Apa tindak lanjut dari hasil Evaluasi Kinerja Akademik di Fakultas Teknik Unpas? | Aksi hasil evaluasi kinerja akademik adalah pemanggilan mahasiswa bersama orang tuanya serta konfirmasi komitmen untuk memperbaiki kinerja akademiknya. | Panduan Akademik 2023/2024 (hal. 92) |

### `MT-008` — Kelulusan & Wisuda (`yudisium_dan_dokumen_kelulusan`)

- **Asal:** `multiturn_20261223_202319.jsonl` (`mt_007`)
- **Topik referensi:** yudisium, ijazah dan transkrip, skpi
- **Tujuan percakapan:** Mahasiswa memahami tiga dokumen kelulusan setelah SK Yudisium (Ijazah, Transkrip Akademik, SKPI), jumlah legalisir @10 eksemplar kecuali memakai TTE, dan biaya yang sudah masuk BPA2DK mulai angkatan 2022.

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Kalau sudah lulus lewat SK Yudisium, tiga dokumen kelulusan apa saja yang bakal diterima? | - | Mahasiswa akan menerima tiga dokumen kelulusan: Ijazah (dilengkapi NINA), Transkrip Akademik, dan SKPI (berisi uraian CPL Prodi yang dilampiri SKPM). | Panduan Akademik 2023/2024 (hal. 86) |
| 2 | `follow_up` | `true` | Legalisirnya dikasih berapa eksemplar, dan bagaimana kalau dokumennya sudah pakai TTE? | Berapa eksemplar legalisir ijazah dan transkrip yang diberikan, dan bagaimana ketentuannya jika memakai TTE? | Legalisir ijazah dan transkrip diberikan masing-masing 10 eksemplar. Jika ketiga dokumen sudah menggunakan TTE, legalisir tidak lagi diberikan. | Panduan Akademik 2023/2024 (hal. 86) |
| 3 | `follow_up` | `true` | Apakah biaya pengurusan ketiganya harus bayar terpisah? | Apakah biaya pengurusan ijazah, transkrip, dan SKPI di FT Unpas harus dibayar terpisah? | Tidak perlu dibayar terpisah mulai angkatan 2022 karena biaya pengurusan ketiga dokumen tersebut sudah masuk ke biaya BPA2DK. | Panduan Akademik 2023/2024 (hal. 86) |

## Multi-Doc (5 percakapan)

### `MT-009` — Kurikulum & Mata Kuliah (`mata_kuliah_pilihan`)

- **Asal:** `multiturn_20261223_202319.jsonl` (`mt_004`)
- **Topik referensi:** mata kuliah pilihan informatika, proyek data science, big data
- **Tujuan percakapan:** Mahasiswa mengetahui kelompok pilihan, bobot SKS, dan CPL untuk mata kuliah Proyek Data Science (IF21P4701) serta Big Data (IF21P2603) dari Daftar Mata Kuliah Informatika dan dokumen Kurikulum.

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Mata kuliah Proyek Data Science (IF21P4701) masuk kelompok pilihan mana menurut Daftar Mata Kuliah Informatika? | - | Proyek Data Science (IF21P4701) masuk ke dalam Kelompok Pilihan IV. | Daftar MK (hal. 6) |
| 2 | `follow_up` | `true` | Berapa bobot SKS-nya dan CPL apa saja yang dibebankan padanya di dokumen kurikulum? | Berapa bobot SKS dan CPL apa saja yang dibebankan pada Proyek Data Science (IF21P4701) dalam Kurikulum Teknik Informatika Unpas 2021? | Proyek Data Science (IF21P4701) berbobot 3 SKS (3-0) dan dibebankan CPL03 serta CPL12. | Kurikulum 2021 (hal. 82) |
| 3 | `follow_up` | `true` | Kalau mata kuliah Big Data (IF21P2603), masuk kelompok pilihan mana dan apa saja CPL-nya? | Masuk kelompok pilihan mana dan apa saja CPL mata kuliah Big Data (IF21P2603) menurut Daftar Mata Kuliah dan Kurikulum Informatika? | Big Data (IF21P2603) masuk dalam Kelompok Pilihan II dan dibebankan CPL03 serta CPL12. | Daftar MK (hal. 5)<br>Kurikulum 2021 (hal. 71) |

### `MT-010` — Kurikulum & Mata Kuliah (`mkwn_cpl_dan_tujuan_prodi`)

- **Asal:** `multiturn_20261224_051335.jsonl` (`mt_014`)
- **Topik referensi:** mkwn kurikulum informatika, cpl01 dan cpl02, tujuan prodi
- **Tujuan percakapan:** Mahasiswa mengetahui daftar empat MKWN beserta bobot minimalnya, pemetaan CPL01 dan CPL02 ke 5 mata kuliah 2 SKS, serta nilai-nilai yang ditanamkan dalam tujuan pertama Program Studi Teknik Informatika.

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Apa saja empat Mata Kuliah Wajib Nasional (MKWN) beserta bobot minimal SKS-nya di kurikulum Teknik Informatika? | - | Empat MKWN masing-masing berbobot minimal 2 SKS adalah Agama, Pancasila, Kewarganegaraan, dan Bahasa Indonesia. | Kurikulum 2021 (hal. 85) |
| 2 | `follow_up` | `true` | Mata kuliah apa saja yang memetakan CPL01 dan CPL02 beserta SKS-nya? | Mata kuliah apa saja yang memetakan CPL01 dan CPL02 beserta bobot SKS-nya dalam kurikulum Teknik Informatika Unpas 2021? | CPL01 dan CPL02 dipetakan pada Agama (IF21W0101, 2 SKS), Pendidikan Pancasila (IF21W0201, 2 SKS), Kewarganegaraan (IF21W0301, 2 SKS), Islam Dasar Ilmu (IF21W0801, 2 SKS), dan Ilmu Budaya Sunda (IF21W0802, 2 SKS). | Kurikulum 2021 (hal. 86) |
| 3 | `follow_up` | `true` | Apa nilai-nilai yang ditekankan pada tujuan pertama prodi Teknik Informatika? | Nilai apa saja yang ditekankan dalam tujuan pertama Program Studi Teknik Informatika Unpas? | Tujuan pertama menekankan nilai luhung elmuna, pengkuh agamana, dan jembar budayana beserta wawasan serta kemampuan akademik dan teknis untuk membangun solusi informatika. | Kurikulum 2021 (hal. 11) |

### `MT-011` — Kurikulum & Mata Kuliah (`struktur_kurikulum_dan_cpl`)

- **Asal:** `multiturn_20261224_051335.jsonl` (`mt_019`)
- **Topik referensi:** kurikulum teknik informatika, machine learning, data science
- **Tujuan percakapan:** Mahasiswa mengetahui total SKS kurikulum 2021 (144 SKS) dan beban Semester VII (17 SKS, 7 MK), posisi semester serta CPL Machine Learning (IF21W0603), dan kelompok pilihan serta CPL Data Science (IF21P3702).

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Berapa total SKS kurikulum Teknik Informatika 2021 dan berapa SKS serta mata kuliah di Semester VII? | - | Total beban studi kurikulum Teknik Informatika 2021 adalah 144 SKS. Semester VII berisi 17 SKS dengan 7 mata kuliah. | Kurikulum 2021 (hal. 84) |
| 2 | `follow_up` | `true` | Kalau mata kuliah Machine Learning (IF21W0603), ada di semester berapa, berapa total MK semester itu, dan apa saja CPL-nya? | Di semester berapa Machine Learning (IF21W0603) diambil, berapa total mata kuliah semester tersebut, dan apa saja CPL-nya? | Machine Learning (IF21W0603) diambil di Semester 6 (total 10 mata kuliah) dan dibebankan CPL03 serta CPL07. | Daftar MK (hal. 3, 4)<br>Kurikulum 2021 (hal. 58) |
| 3 | `follow_up` | `true` | Bagaimana dengan Data Science (IF21P3702), masuk kelompok pilihan mana dan apa CPL-nya? | Masuk kelompok pilihan mana dan apa saja CPL mata kuliah Data Science (IF21P3702) dalam Daftar Mata Kuliah dan Kurikulum Informatika? | Data Science (IF21P3702) masuk dalam Kelompok Pilihan III dan dibebankan CPL03 serta CPL12. | Daftar MK (hal. 6)<br>Kurikulum 2021 (hal. 77) |

### `MT-012` — MBKM (`program_mbkm_ft`)

- **Asal:** `multiturn_20261224_051335.jsonl` (`mt_018`)
- **Topik referensi:** pembiayaan mbkm, konversi sks mbkm, bentuk kegiatan mbkm
- **Tujuan percakapan:** Mahasiswa memahami klasifikasi pembiayaan MBKM, perbedaan Fully vs Partially MBKM serta batas akumulasi konversi SKS (40 SKS), dan lima bentuk minimal kegiatan MBKM mandiri di FT.

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Dari sisi pembiayaan, kegiatan MBKM dibagi menjadi apa saja dan siapa yang membiayainya? | - | Terdapat 3 kategori pembiayaan: MBKM Kemendikbud Dikti (dibiayai Dikti), MBKM Mandiri yang ditawarkan lembaga di Unpas/prodi (dibiayai Unpas), dan MBKM Mandiri oleh mahasiswa (dibiayai orang tua mahasiswa). | Panduan Akademik 2023/2024 (hal. 92, 93) |
| 2 | `follow_up` | `true` | Apa perbedaan pelaksanaan Fully MBKM dan Partially MBKM, serta berapa batas maksimal akumulasi konversi SKS-nya? | Apa perbedaan Fully MBKM dan Partially MBKM serta berapa batas akumulasi konversi SKS semua MBKM di FT Unpas? | Fully MBKM belajar penuh di luar kampus satu semester dengan konversi 20 SKS; Partially MBKM menggabungkan luar kampus dan PBM di dalam kampus sehingga SKS campuran. Akumulasi konversi MBKM sebelumnya harus kurang dari 30 SKS, dengan maksimal total 40 SKS. | Panduan Akademik 2023/2024 (hal. 93) |
| 3 | `follow_up` | `true` | Bentuk kegiatan MBKM mandiri apa saja yang minimal ditawarkan prodi di FT? | Apa saja bentuk kegiatan MBKM mandiri yang minimal ditawarkan program studi di Fakultas Teknik Unpas? | Minimal terdiri atas Pertukaran Pelajar, Magang, Studi Independent, Wirausaha, dan KKN Bina Desa. | Panduan Akademik 2023/2024 (hal. 93) |

### `MT-013` — Evaluasi, Pelanggaran & Sanksi (`pelanggaran_lintas_dokumen`)

- **Asal:** `multiturn_20261223_202319.jsonl` (`mt_006`)
- **Topik referensi:** pelanggaran berat, sanksi berat, tata tertib mahasiswa
- **Tujuan percakapan:** Mahasiswa mengetahui perbedaan kategori serta sanksi pelanggaran berat antara Buku Panduan Akademik FT (skorsing maksimal 4 semester) dan Tata Tertib Pedoman Kemahasiswaan (diserahkan kepada pihak berwajib sesuai hukum).

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Apa saja contoh pelanggaran berat dan sanksinya menurut Buku Panduan Akademik FT Unpas? | - | Contoh pelanggaran berat di Panduan Akademik FT meliputi pelanggaran sedang yang diulang lebih dari 3 kali, menjadi/meminta joki ujian, pemalsuan nilai ujian, plagiarisme skripsi/tugas akhir/publikasi ilmiah, menggunakan narkoba, dan tindakan asusila. Sanksinya adalah skorsing perkuliahan maksimal 4 semester. | Panduan Akademik 2023/2024 (hal. 91) |
| 2 | `follow_up` | `true` | Apakah sama dengan sanksi berat di Tata Tertib Pedoman Kemahasiswaan Unpas? | Apakah sanksi pelanggaran berat di Tata Tertib Pedoman Kemahasiswaan Unpas sama dengan Panduan Akademik FT? | Tidak sama. Di Tata Tertib Pedoman Kemahasiswaan, sanksi berat adalah menyerahkan kasusnya kepada pihak berwajib sesuai hukum dan perundang-undangan yang berlaku, bukan skorsing maksimal 4 semester. | Pedoman Kemahasiswaan (hal. 110) |

## Topic Switch (3 percakapan)

### `MT-014` — MBKM (`mbkm_dan_penilaian`)

- **Asal:** `multiturn_20261223_202319.jsonl` (`mt_003`)
- **Topik referensi:** program mbkm, skala penilaian akademik
- **Tujuan percakapan:** Mahasiswa mengetahui konversi 20 SKS dan syarat umum MBKM (lewat semester 4, >=70 SKS, IPK >=3,0), lalu beralih topik dan mengetahui konversi nilai angka 75 ke grade AB dengan bobot 3,5.

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Kalau ikut Fully MBKM selama satu semester penuh, dapat konversi berapa SKS? | - | Mahasiswa Fully MBKM berhak mendapatkan konversi 20 SKS. | Panduan Akademik 2023/2024 (hal. 93) |
| 2 | `follow_up` | `true` | Syarat minimal semester, SKS lulus, dan IPK buat ikut program itu apa? | Apa saja syarat minimal semester, SKS lulus, dan IPK untuk mengikuti program MBKM di FT Unpas? | Syarat umum MBKM antara lain sudah melalui semester 4, SKS lulus minimal 70, dan IPK minimal 3,0. | Panduan Akademik 2023/2024 (hal. 93) |
| 3 | `topic_switch` | `true` | Ganti topik, kalau di FT Unpas nilai akhir saya 75 dari 100, dapat huruf apa dan berapa bobot angkanya? | - | Nilai 75 berada pada rentang 70-79,9 sehingga mendapat grade AB dengan bobot angka 3,5 (peringkat Sangat Baik). | Panduan Akademik 2023/2024 (hal. 78) |

### `MT-015` — Kemahasiswaan & Tata Tertib (`organisasi_kemahasiswaan_dan_khs`)

- **Asal:** `multiturn_20261223_202319.jsonl` (`mt_010`)
- **Topik referensi:** organisasi kemahasiswaan, khs dan penilaian
- **Tujuan percakapan:** Mahasiswa memahami perbedaan UKM dan HMJ, pihak pengesah UKM dan masa jabatan ketua BEM, lalu beralih topik ke cara melihat nilai di menu KHS (mengisi kuesioner terlebih dahulu).

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Apa perbedaan kedudukan dan tugas antara UKM dan HMJ di Unpas? | - | UKM berkedudukan di tingkat Universitas dalam bidang minat, bakat, dan kesejahteraan; sedangkan HMJ berkedudukan di tingkat Jurusan untuk menyelenggarakan kegiatan ekstrakurikuler yang bersifat penalaran dan keilmuan sesuai program studi. | Pedoman Kemahasiswaan (hal. 67, 69) |
| 2 | `follow_up` | `true` | Kalau kepengurusan UKM itu disahkan oleh siapa, dan masa jabatan ketua BEM berapa lama? | Siapa yang mengesahkan kepengurusan UKM dan berapa lama masa kerja kepengurusan BEM Unpas? | Keanggotaan dan kepengurusan UKM disahkan oleh Pimpinan Universitas. Masa kerja kepengurusan BEM adalah 1 (satu) tahun dan ketua tidak dapat dipilih kembali untuk periode berikutnya. | Pedoman Kemahasiswaan (hal. 67, 68) |
| 3 | `topic_switch` | `true` | Pindah topik ya, di mana saya bisa melihat nilai mata kuliah dan apa syarat supaya nilainya muncul? | - | Nilai dilihat di menu KHS, dengan syarat mahasiswa harus mengisi kuesioner terlebih dahulu. | Panduan Akademik 2023/2024 (hal. 79) |

### `MT-016` — Fasilitas & Umum Unpas (`lab_bahasa_dan_sejarah_unpas`)

- **Asal:** `multiturn_20261224_051335.jsonl` (`mt_016`)
- **Topik referensi:** laboratorium bahasa inggris, sejarah universitas pasundan
- **Tujuan percakapan:** Mahasiswa mengetahui sistem pembelajaran online dan sertifikat TOEFL PBT Lab Bahasa Inggris FT, lalu beralih topik ke sejarah berdirinya Unpas (14 Nopember 1960, FH & FISIP) dan pembukaan Fakultas Teknologi (1961).

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Seperti apa sistem pembelajaran di Laboratorium Bahasa Inggris FT Unpas dan apa sertifikat hasil akhirnya? | - | Laboratorium Bahasa Inggris FT berupa Online Laboratory dengan pembelajaran full online dan ujian onsite menggunakan komputer. Hasil akhirnya adalah sertifikat TOEFL PBT. | Panduan Akademik 2023/2024 (hal. 95) |
| 2 | `topic_switch` | `true` | Ganti topik, kapan Universitas Pasundan berdiri dan fakultas apa saja yang ada waktu pertama berdiri? | - | Universitas Pasundan berdiri tanggal 14 Nopember 1960, didukung dua fakultas awal yaitu Fakultas Hukum (FH) dan Fakultas Ilmu Sosial dan Politik (FISIP). | Pedoman Kemahasiswaan (hal. 5) |
| 3 | `follow_up` | `true` | Kapan Fakultas Teknologi dibuka dan apa dua jurusan pertamanya? | Kapan Fakultas Teknologi Unpas dibuka dan apa dua jurusan pertamanya? | Fakultas Teknologi (FT) dibuka pada tahun 1961 dengan jurusan Teknologi Makanan dan Teknik Produksi. | Pedoman Kemahasiswaan (hal. 5) |

## Ambiguous (2 percakapan)

### `MT-017` — Evaluasi, Pelanggaran & Sanksi (`sanksi_akademik`)

- **Asal:** `multiturn_20261223_202319.jsonl` (`mt_005`)
- **Topik referensi:** pelanggaran akademik, sanksi akademik
- **Tujuan percakapan:** Setelah disambut, mahasiswa memperoleh penjelasan kategori dan sanksi untuk menyontek saat ujian (ringan, surat peringatan) serta pemalsuan kehadiran di kelas (sedang, nilai E hingga skorsing maksimal 2 semester).

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `greeting` | `-` | Halo min, mau tanya soal aturan pelanggaran akademik nih. | - | - | - |
| 2 | `initial` | `true` | Kalau ketahuan nyontek saat ujian itu masuk pelanggaran kategori apa dan sanksinya apa menurut panduan FT? | - | Menyontek saat ujian termasuk pelanggaran ringan, dengan sanksi berupa surat peringatan. | Panduan Akademik 2023/2024 (hal. 91) |
| 3 | `follow_up` | `true` | Nah kalau pemalsuan kehadiran mahasiswa di kelas, masuk kategori apa dan sanksinya bisa sampai berapa semester? | Masuk kategori pelanggaran apa dan apa sanksi pemalsuan kehadiran mahasiswa di kelas menurut Buku Panduan Akademik FT Unpas? | Pemalsuan kehadiran mahasiswa di kelas termasuk pelanggaran sedang. Sanksinya mulai dari nilai E pada mata kuliah tertentu sampai skorsing paling lama 2 semester. | Panduan Akademik 2023/2024 (hal. 91) |

### `MT-018` — Kemahasiswaan & Tata Tertib (`tata_tertib_dan_keberatan`)

- **Asal:** `multiturn_20261224_051335.jsonl` (`mt_017`)
- **Topik referensi:** tata tertib mahasiswa, keberatan sanksi
- **Tujuan percakapan:** Setelah disambut, mahasiswa mengetahui larangan pakaian kaos oblong/sandal dan sanksi ringan tata tertib, serta prosedur dan batas waktu pengajuan keberatan sanksi ringan.

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `greeting` | `-` | Halo, mau konsultasi soal tata tertib mahasiswa dan hak keberatan sanksi. | - | - | - |
| 2 | `initial` | `true` | Kalau mahasiswa memakai kaos oblong atau sandal di kampus, apakah melanggar tata tertib dan apa saja sanksi ringannya? | - | Ya, memakai kaos oblong/tidak berkerah atau sandal dilarang dan termasuk pelanggaran ringan. Sanksi ringannya meliputi teguran lisan/tulisan, ganti rugi barang rusak/hilang, dikeluarkan dari kuliah/ujian, atau tidak diberi layanan administrasi dan akademik selama 1 bulan. | Pedoman Kemahasiswaan (hal. 108, 109) |
| 3 | `follow_up` | `true` | Jika merasa sanksi ringan itu tidak sesuai, ke siapa keberatan diajukan dan berapa lama batas waktunya? | Ke siapa dan berapa lama batas waktu pengajuan keberatan sanksi ringan menurut Tata Tertib Mahasiswa Unpas? | Keberatan atas sanksi ringan diajukan tertulis kepada Dekan melalui Pembantu Dekan III dalam jangka waktu 7 hari sejak diterimanya surat keputusan, dan jawaban akhir wajib diberikan dalam 14 hari kerja (jika lewat, keberatan dianggap dikabulkan). | Pedoman Kemahasiswaan (hal. 111) |

## Unanswerable (2 percakapan)

### `MT-019` — Kelulusan & Wisuda (`skpm_dan_wisuda`)

- **Asal:** `multiturn_20261224_051335.jsonl` (`mt_020`)
- **Topik referensi:** skpm dan skpi, wisuda
- **Tujuan percakapan:** Mahasiswa mengetahui pengertian SKPM sebagai syarat kelulusan dan lampiran SKPI serta jadwal umum dan prasyarat wisuda, lalu sistem jujur menolak memberi nominal biaya dan tanggal pasti wisuda bulan depan yang tidak tersedia di dokumen.

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Apa itu SKPM dan apakah SKPM wajib dipenuhi sebagai syarat kelulusan? | - | SKPM adalah nilai kredit sebagai penghargaan kegiatan kemahasiswaan. Berdasarkan SK Rektor nomor 4/Unpas.R/SK/I/2023, SKPM harus memiliki nilai poin di atas ambang tertentu sebagai syarat kelulusan dan menjadi lampiran dokumen SKPI. | Panduan Akademik 2023/2024 (hal. 80) |
| 2 | `follow_up` | `true` | Kapan biasanya Unpas menggelar wisuda dalam setahun, dan apa prasyarat agar terdaftar sebagai peserta undangan wisuda? | Berapa kali dan bulan apa biasanya wisuda Unpas digelar serta apa prasyarat terdaftar sebagai peserta undangan wisuda? | Wisuda diadakan dua kali dalam satu tahun akademik (wisuda ganjil dan genap), umumnya pada bulan Mei dan November. Prasyarat terdaftar sebagai peserta undangan wisuda adalah telah menuntaskan proses yudisium. | Panduan Akademik 2023/2024 (hal. 65, 85) |
| 3 | `unanswerable` | `false` | Berapa nominal biaya wisuda dan tanggal pasti wisuda saya bulan depan? | - | Informasi nominal biaya wisuda dan tanggal pasti pelaksanaan wisuda bulan depan tidak tersedia dalam dokumen yang ada. Silakan cek kalender akademik di SITU 2.0 atau hubungi Biro Administrasi Akademik/panitia wisuda Unpas. | - |

### `MT-020` — Kemahasiswaan & Tata Tertib (`beasiswa_kip_kuliah`)

- **Asal:** `multiturn_20261223_202319.jsonl` (`mt_009`)
- **Topik referensi:** beasiswa kip kuliah, pendaftaran beasiswa
- **Tujuan percakapan:** Mahasiswa mengetahui tata cara pendaftaran KIP Kuliah dan ketentuan jika belum memiliki KIP/KKS, lalu sistem secara jujur menolak memeriksa status lolos verifikasi pribadi karena data individual tidak tersedia di dokumen.

| Turn | Tipe | Ans. | Input Mahasiswa | Standalone Query | Kunci Jawaban | Dokumen & Hal. PDF |
|---:|---|---|---|---|---|---|
| 1 | `initial` | `true` | Bagaimana tata cara pendaftaran beasiswa KIP Kuliah menurut Pedoman Kemahasiswaan Unpas? | - | Pendaftaran KIP Kuliah dilakukan secara online melalui laman kip-kuliah.kemdikbud.go.id atau secara mobile dengan mengunduh dan menginstal KIP Kuliah mobile apps berbasis Android di Play Store. | Pedoman Kemahasiswaan (hal. 122) |
| 2 | `follow_up` | `true` | Kalau saya belum punya kartu KIP atau KKS, masih boleh daftar nggak? | Apakah calon mahasiswa yang belum memiliki KIP atau KKS tetap boleh mendaftar KIP Kuliah menurut Pedoman Kemahasiswaan Unpas? | Tetap boleh mendaftar asalkan memenuhi persyaratan tidak mampu secara ekonomi sesuai ketentuan. | Pedoman Kemahasiswaan (hal. 121) |
| 3 | `unanswerable` | `false` | Tolong cek apakah pendaftaran KIP Kuliah atas nama saya sudah lolos verifikasi kampus atau belum. | - | Informasi status verifikasi pribadi pendaftaran KIP Kuliah tidak tersedia dalam dokumen yang ada. Silakan cek melalui sistem resmi atau hubungi Biro Kemahasiswaan dan Alumni Unpas. | - |
