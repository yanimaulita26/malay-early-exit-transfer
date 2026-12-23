# E12 — Praregistrasi: encoder berbahasa target (Melayu/Indonesia) vs transfer yang ditala

STATUS: FINAL UNTUK DIBEKUKAN (versi 1.0, disusun 21 Desember 2026). Berkas ini belum dibekukan sampai peneliti mencatat MD5 dan tanggalnya, mendaftarkannya di OSF (stempel waktu), dan meng-commit-nya ke repositori SEBELUM sel pelatihan notebook dijalankan. Butir bertanda [PERIKSA] harus dikonfirmasi peneliti.

Dibekukan pada: [isi tanggal] | MD5: [isi] | ID registrasi OSF: [isi] | commit: [isi]

## 1. Pertanyaan dan latar
Lengan "target saja yang ditala" pada Jurnal 2 (J2) adalah fine-tune ulang encoder multibahasa yang sama (mBERT, XLM-R). Pembanding yang lebih kuat adalah encoder yang dilatih pada bahasa target atau bahasa terkait. E12 menjawab SATU pertanyaan:

> Pada target Melayu dengan label sangat sedikit, apakah encoder berbahasa Melayu/Indonesia yang di-fine-tune hanya pada label Melayu, dengan anggaran penalaan yang sama, mencapai atau melampaui lengan transfer XLM-R (ID→MS) yang ditala?

E12 tidak mengubah hasil Experiment 1 sampai 5 dan tidak menguji transfer pada encoder baru.

## 2. Batas terhadap Jurnal 1 (J1) — tidak boleh tumpang tindih
J1 (calibrated early exit) tidak diubah dan tidak dikutip hasilnya di E12. Perbedaan:

| Aspek | J1 | E12 |
|---|---|---|
| Pertanyaan | kalibrasi early exit dalam tiap bahasa | pembanding encoder bahasa target untuk transfer ID→MS |
| Metode | TSC dan APC-Exit | tidak ada metode baru |
| Early exit | dievaluasi | TIDAK dievaluasi; hanya kepala akhir |
| Pelatihan | mBERT bersama tiga bahasa | satu bahasa target (MS), target saja |
| Data | tiga bahasa + MASSIVE | korpus Melayu J2 saja; tanpa MASSIVE |
| Backbone | mBERT; DistilBERT dan IndoBERT sebagai pemeriksaan | EM dan EI sebagai pembanding target saja |
| Hasil yang dibagi | — | tidak ada angka, gambar, atau teks |

Pengungkapan: J1 memakai IndoBERT sebagai backbone early exit dan memakai belahan Melayu yang sama dengan J2 (versi dan checksum di Suplemen S-A J2). E12 memakai IndoBERT hanya sebagai klasifikator Melayu target saja. Kepala keluar di bagian dalam tetap dilatih karena resep identik dengan lengan A di E6, tetapi tidak dievaluasi dan tidak dilaporkan. Hasil E12 dilaporkan di J2 saja.

## 3. Cakupan
Hanya target Melayu (MS; 2.644 latih / 294 valid / 735 uji; 258 negatif dan 477 positif pada uji; belahan `split_malay`, random_state = 42). n = 40 dan n = 381 (subset berstrata bersarang, `subsample_n`, salt 20.000). Lima seed: 42, 123, 2024, 7, 99 (sama dengan E6, sehingga pasangan seed dengan lengan referensi memungkinkan).

## 4. Lengan
| Kode | Model | Perlakuan |
|---|---|---|
| EM | `mesolitica/bert-base-standard-bahasa-cased` [PERIKSA: dapat dimuat di Colab; notebook Langkah 9 memeriksanya] | target saja, resep dan anggaran penalaan IDENTIK dengan lengan A di E6 |
| EI | `indobenchmark/indobert-base-p1` | target saja, identik dengan EM |
| T (referensi) | XLM-R, sumber ID, target MS, ditala (`T|ID>MS|n`) | HASIL E6 YANG SUDAH ADA, tidak dilatih ulang |
| T2 (referensi sekunder) | mBERT, sumber ID, target MS, ditala | idem |
| A (deskriptif) | lengan target saja XLM-R dan mBERT (`A|MS|n`) | idem |

Resep (dibekukan, sama dengan E6): AdamW, weight decay 0,01, warm-up 0,1, fp16, clipping 1,0, batch 16; grid LR {1e-5, 2e-5, 5e-5} × 5 titik cek epoch; epoch = min(60, max(10, ceil(160/ceil(n/16)))) [n = 40: 54; n = 381: 10]; pemilih: macro-F1 validasi kepala akhir; seri → LR lebih kecil, lalu epoch lebih awal; bobot keluar linear w_l = l/78; tanpa bobot kelas; maks. panjang 128. Yang dievaluasi: kepala akhir saja.

Syarat arsitektur (diperiksa notebook sebelum pelatihan): EM dan EI harus `bert`, 12 layer, lebar 768. Bila tidak dapat dimuat atau arsitektur berbeda: BERHENTI, jangan mengganti model diam-diam. Penggantian hanya lewat Amandemen (bagian 9) yang ditulis sebelum menjalankan apa pun.

Referensi T dipilih SEBELUM data dan tidak boleh diganti dengan "lengan transfer terbaik" setelah melihat hasil.

## 5. Ukuran dan statistik
* Utama: macro-F1 pada titik operasi dicocokkan-prevalensi (MOP; diagnostik oracle, bukan aturan penerapan, definisi seperti naskah J2). Sekunder: macro-F1 argmax dan AUC.
* Interval: bootstrap dua tingkat (seed, lalu butir uji), 2.000 resampel, kode dan fungsi sama dengan E6 (`Ctx`, `stat_matrix`). Butir uji yang sama untuk semua lengan. Selisih dipasangkan per seed; bila logit lengan referensi tidak tersedia untuk seed tertentu, analisis berhenti dengan galat (tidak diam-diam tidak berpasangan) dan dicatat sebagai penyimpangan.
* Empat kontras utama (H-E12-1 sampai -4): interval tingkat keluarga 98,75% (koreksi Bonferroni 0,05/4 pada batas interval). Semua kontras lain deskriptif, interval 95%, tanpa keputusan.
* Margin: ±0,02 macro-F1 (MOP).

## 6. Hipotesis dan aturan keputusan
* **H-E12-1 (non-inferioritas, n = 40):** EM − T. DIDUKUNG bila batas bawah ≥ −0,02. Bila batas atas < −0,02: T lebih baik (terbukti). Selain itu: tidak disimpulkan.
* **H-E12-2 (n = 40):** idem untuk EI.
* **H-E12-3 (ekuivalensi, n = 381):** EM − T berada dalam ±0,02: didukung hanya bila seluruh interval berada dalam margin.
* **H-E12-4 (n = 381):** idem untuk EI.
* Tidak ada pembulatan "mendukung" bila interval melewati margin. Hasil ditulis sebagai selisih dengan interval.

## 7. Komitmen interpretasi (ditulis sebelum data)
1. H-E12-1 atau -2 didukung: J2 menyatakan bahwa pada n = 40 keuntungan transfer ID→MS tidak melampaui encoder bahasa target yang ditala dengan anggaran yang sama; klaim "transfer membantu" dibatasi pada pembanding multibahasa dan diturunkan dari kontribusi utama.
2. Keduanya tidak didukung dan T lebih baik: transfer tetap berguna terhadap pembanding bahasa target; dilaporkan apa adanya.
3. Hasil campuran (EM dan EI berbeda arah): kedua kontras dilaporkan sendiri-sendiri; tidak ada kesimpulan tunggal.
4. Apa pun hasilnya dilaporkan. Penyimpangan dari berkas ini dicatat dengan alasannya.
5. Tidak ada klaim mekanisme, tidak ada klaim efisiensi komputasi, dan tidak ada klaim di luar korpus Melayu ini.

## 8. Keterbatasan yang diakui sebelum data
* **Kontaminasi:** EM dilatih pada teks Melayu/Bahasa yang mungkin mencakup berita lokal, dan korpus uji berasal dari repositori publik; tumpang tindih tidak dapat diperiksa dari sini. EM dibaca sebagai batas atas; EI (pra-latih Indonesia) dilaporkan berdampingan untuk melihat apakah selisih bergantung pada tumpang tindih itu.
* Satu korpus Melayu, satu genre (berita); label berisik (audit satu annotator plus rater AI); E12 tidak memperluas cakupan itu.
* LLM few-shot TIDAK diuji di E12 (keputusan: di luar cakupan J2). Itu keterbatasan yang dinyatakan di naskah dan calon pekerjaan terpisah.
* Hanya dua ukuran data dan satu pasangan sumber-target (ID→MS).
* Kemungkinan runtuh ke satu kelas pada n = 40 dihitung, tidak dibuang; jumlahnya dilaporkan (`e12_runtuh.csv`).
* "Praregistrasi" berarti dibekukan oleh penulis dan didaftarkan di OSF sebelum eksekusi; tanggal berkas dan stempel OSF dilaporkan apa adanya.

## 9. Prosedur pembekuan dan eksekusi
1. Peneliti membaca dan menyetujui berkas ini; isi bagian [PERIKSA].
2. Hitung MD5 berkas ini, catat tanggalnya, daftarkan di OSF Registries (draft → register) dan simpan ID registrasi.
3. Commit ke repositori (folder baru `E12/`, bukan `Praregistrasi/` dan bukan `Hasil/`) SEBELUM menjalankan Langkah 11 notebook.
4. Jalankan notebook berurutan (Langkah 1–11); setelah semua 20 model selesai, jalankan Langkah 12 SEKALI.
5. Unggah `results_e12_*.json` dan CSV ke `E12/` setelah eksekusi dan beri tanda "setelah eksekusi".
6. Amandemen (bila ada): ditulis di bagian ini dengan tanggal dan alasan, sebelum data yang terkena amandemen dilihat. Amandemen di bawah ditambahkan setelah eksekusi; teks di atasnya tidak diubah.

   **Amandemen 1 (dicatat 23 Desember 2026; keputusan diambil 22 Desember 2026).** Lima seed berpasangan yang direncanakan diubah menjadi tiga (42, 123, 2024), karena file referensi XLM-R E6M hanya memuat tiga seed itu. Perubahan dibuat ketika analisis berhenti pada pemeriksaan kelengkapan seed, sebelum kontras apa pun dihitung. Berkas hasil model sudah ada saat itu; yang belum ada adalah kontras. Kontras berpasangan terhadap XLM-R memakai tiga seed; kontras antar encoder bahasa target (EM dan EI) tetap memakai lima seed.

   **Amandemen 2 (dicatat 23 Desember 2026).** Butir 2 dan bagian 8 menyebut pendaftaran di OSF. Pendaftaran itu tidak dilakukan. Berkas ini dibekukan oleh penulis pada 21 Desember 2026 sebelum eksekusi dan tidak didaftarkan secara independen; naskah J2 menyatakannya demikian.

## 10. Anggaran
20 model (2 encoder × 5 seed × 2 n), masing-masing 3 LR × 5 titik cek; perkiraan kasar 1 sampai 2 jam T4 [belum diukur]. Tidak ada percobaan lain.
