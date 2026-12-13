# Lembar pelaksanaan Bab V

Lengkapi bagian desain sebelum pengambilan jawaban. Salin baris tabel sesuai jumlah unit. Biarkan hasil kosong sampai ada pengamatan.

## Desain dan konfigurasi

| Data yang dicatat | Nilai aktual atau lokasi bukti |
|---|---|
| ID run, tanggal, revisi Git, arsip perubahan lokal jika working tree kotor | |
| Lokasi asal/publikasi dan edisi tiap PDF, hash, pemeriksa, hasil tinjauan halaman OCR gagal/kosong | |
| Versi dan hash kedua split, jumlah per kategori, pemakaian terdahulu, waktu pembekuan, koreksi dan alasan | |
| Koleksi dan versi indeks, ID dokumen/chunk, manifest pembangunan, model OCR dan embedding saat indexing, ukuran/satuan/overlap/encoding | |
| Strategi, k, variasi kueri, penyedia/model reranker dan fallback, ekspansi ±1, status graf aktual | |
| Model/penyedia jawaban dan rewrite, versi instruksi, temperatur dan reasoning, grounding editor | |
| Keadaan cache pencarian dan reranking sebelum percobaan, perangkat, kanal, beban bersamaan | |
| Versi RAGAS, model/penyedia judge, kelas/versi prompt metrik, mode Factual Correctness, retry transport dan judge | |
| Pengulangan direncanakan, minimum sah, kebijakan retry dan perlakuan run terputus | |

Usulan untuk contoh kecil ini adalah satu percobaan per pertanyaan, minimum satu skor sah. Jika ada pengulangan, rata-ratakan skor sah per ID terlebih dahulu, lalu rata-ratakan antar-ID dengan bobot sama. Untuk sebaran gunakan minimum–maksimum skor per ID dan sebutkan ukurannya di tabel. Tetapkan pilihan akhir sebelum menjalankan. Laporkan seluruh percobaan, termasuk yang terhenti atau dicoba kembali.

## Rujukan dan kelayakan

| ID / rentang | Doc ID, halaman PDF / cetak | Pemeriksa, tanggal | Syarat, angka dan petikan sesuai? | Keputusan, alasan, versi koreksi |
|---|---|---|---|---|
| | | | | |

## Skor utama dan bukti pendukung interpretasi

| Metrik | Total ID final | Tidak layak + alasan | Layak N | Skor sah n | Gagal/hilang di antara yang layak + alasan | Rerata | Min–maks |
|---|---|---|---|---|---|---|---|
| Passage Recall@k | | | | | | | |
| Cakupan konteks akhir | | | | | | | |
| Context Recall | | | | | | | |
| Faithfulness | | | | | | | |
| Factual Correctness (F1) | | | | | | | |

Hitung N dari seluruh pertanyaan yang layak untuk metrik tersebut sebelum menghitung kegagalan teknis. Catat gangguan layanan, jawaban kosong dan kegagalan judge menurut ID dan pengulangan. Jika judge tidak mengembalikan kolom atau skor, tandai tidak tersedia. Simpan skor nol yang sah. Jika n = 0, tulis “tidak tersedia” untuk rerata maupun sebaran.

| ID, kategori, pengulangan | Rentang ditemukan/terlewat per tahap | Jumlah chunk / karakter | Klaim sistem, klaim rujukan, dukungan aktual | Interpretasi dan jumlah kasus serupa |
|---|---|---|---|---|
| | | | | |

## Audit sitasi

Pisahkan klaim faktual yang dapat diuji sendiri. Nomori klaim sebelum melihat penilaian pasangan. Catat juga klaim yang tidak mempunyai penanda. Untuk satu klaim dengan dua sitasi, buat dua pasangan. Hitung satu rujukan unik per ID, giliran, pengulangan dan nomor sitasi yang benar-benar dirujuk. Simpan kutipan dan nomor halaman apa adanya.

| ID/giliran/ulang | ID klaim dan teks | Perlu bukti? | Sitasi pendukung | Layak? Alasan jika tidak | Tercakup? |
|---|---|---|---|---|---|
| | | | | | |

| ID/giliran/ulang | ID klaim | Nomor sitasi | Petikan pembukti dan doc ID | Layak? Alasan jika tidak | Didukung? |
|---|---|---|---|---|---|
| | | | | | |

| ID/giliran/ulang/sitasi | Dokumen dan petikan | Halaman ditampilkan / PDF fisik / cetak | Layak? Alasan jika tidak | Seluruh metadata cocok? |
|---|---|---|---|---|
| | | | | |

Cakupan = klaim dengan minimal satu sitasi pendukung / klaim layak yang perlu bukti. Ketepatan = pasangan didukung / seluruh pasangan layak. Kecocokan metadata = rujukan yang dokumen, petikan, dan halamannya cocok / seluruh rujukan layak. Bila halaman keliru dan dokumen dapat diperiksa, catat kesalahan metadata. Jika sumber atau petikan tidak tersedia, pisahkan unit tak terperiksa per aspek. Catat penilai, waktu, keputusan awal, cara menyelesaikan perbedaan, dan hasil uji ulang N-01b.

## Skenario khusus

| ID, kelompok, pengulangan | Sesi dan giliran yang terekam | Kriteria terpenuhi per giliran dan bukti aktual | Lulus / gagal / belum diperiksa | Jenis kegagalan atau alasan |
|---|---|---|---|---|
| | | | | |

Periksa kondisi bukti aktual pada skenario kosong dan parsial. Jika korpus ternyata menjawab aspek yang diasumsikan hilang, catat ketidaksesuaian kondisi dan jumlahnya. Satu skenario lulus bila seluruh kriteria pada urutan giliran terpenuhi. Gangguan layanan pada kasus yang dicoba masuk sebagai gagal layanan. Laporkan lulus/diperiksa per kelompok, percakapan yang belum dijalankan, serta jumlah percakapan dan giliran secara terpisah.
