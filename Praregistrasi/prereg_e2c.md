# E2c — Praregistrasi (perluasan E2/E2b, Jurnal 2): pembobotan kelas, titik operasi yang disamakan, dan latensi

Ditetapkan pada 11 Oktober 2026, SEBELUM E2c dijalankan. Hasil E2 dan E2b (lima seed) sudah diketahui; E2c menutup tiga celah antara Jurnal 2 dan proposal disertasi (Subbab 3.6 dan 3.7): (i) pembobotan kelas sebagai pembanding transfer pada RQ3, (ii) perbandingan pada titik operasi yang disamakan, (iii) latensi batch 1. Jangan diubah setelah melihat hasil E2c.

## Latar belakang (hasil E2/E2b, bukan hasil E2c)
Transfer Indonesia → Melayu tidak menaikkan F1-makro pada fraksi 10% (B − A = +0,002; CI dua tingkat [−0,027; +0,034]). Keuntungan besar pada fraksi 5% sama untuk semua sumber dan sebagian besar hilang bila keputusan dikoreksi prior (selisih F1 dari 0,218 menjadi sekitar 0,033). Pada E2, model transfer berhenti lebih dini pada θ = 0,8 (hemat FLOPs 37–44% vs 28%), tetapi diamati pada data yang sama dengan tempat pengamatan itu dibuat.

## Data dan model
Data target: Melayu, pembagian dan 735 teks uji identik dengan E2 (258 negatif, 477 positif). Sumber: NusaX Indonesia, 381 teks latih (192 negatif, 189 positif). Model, resep, aturan keluar, FLOPs analitik, dan seed identik dengan E2 (mBERT 12 layer, satu kepala linear per layer, bobot loss keluar linear, 5 epoch, batch 16, LR 2e-5; seed 42, 123, 2024, 7, 99).

## Kondisi
* A: hanya Melayu. B: NusaX Indonesia (381) → Melayu.
* Pembobotan pada tahap Melayu saja: U = tanpa bobot; W = cross-entropy berbobot kelas seimbang pada SETIAP kepala keluar, w_c = n / (2 n_c) dihitung dari label latih subset Melayu yang dipakai (tahap sumber NusaX seimbang dan tanpa bobot).
* Fraksi Melayu 5% (132), 10% (265), 100% (2.644); B juga zero-shot (tanpa bobot). Model dilatih ulang (bukan disalin dari E2) karena logit harus disimpan; hasil A_U dan B_U dapat berbeda sedikit dari E2 karena GPU tidak sepenuhnya deterministik.
* Untuk kondisi W, koreksi prior pasca-latih memakai prior efektif seimbang (0,5; 0,5), bukan prior data, agar koreksi tidak terhitung dua kali.

## Ukuran hasil
* **Keputusan argmax**, kedalaman penuh (ent_−1,0): F1-makro dan recall kelas negatif.
* **Titik operasi yang disamakan (MOP):** prediksi tepat 258 teks negatif, yaitu teks dengan skor (logit negatif − logit positif) tertinggi. Jumlah 258 adalah jumlah negatif sebenarnya pada himpunan uji, sehingga MOP adalah diagnostik prevalensi-orakel, bukan aturan yang dapat dipakai saat penerapan.
* **AUC** kelas positif dari logit kepala akhir (tanpa ambang).
* **Hemat FLOPs per butir** pada θ = 0,3 dan θ = 0,8, dihitung sebagai 1 − Σ(layer_i · f_i) / Σ(12 · f_i), dengan f_i FLOPs satu layer untuk teks i.
* **Latensi** per teks, batch 1, tanpa padding, tokenisasi dikecualikan, sinkronisasi GPU sebelum dan sesudah, 10 teks pemanasan lalu 100 teks uji pertama, dengan pemotongan nyata; dilaporkan model GPU. Deskriptif, tanpa uji hipotesis.

## Hipotesis dan keputusan
Titik akhir UTAMA (koreksi Holm atas tiga; didukung bila batas bawah CI95 dua tingkat > 0):
* **H11 (pembobotan menaikkan recall negatif).** Recall negatif A_W − A_U pada f = 10%, argmax, kedalaman penuh.
* **H12 (transfer membantu bila titik operasi dikendalikan).** F1-makro pada MOP, B_U − A_U, f = 10%.
* **H13 (transfer membuat model berhenti lebih dini).** Selisih hemat FLOPs pada θ = 0,8, B_U − A_U, f = 10%.

Sekunder (Holm atas seluruh kontras sekunder; ditulis lengkap di kode): efek pembobotan (W − U) pada F1-makro, recall negatif, dan F1 pada MOP, untuk A dan B pada f = 5%, 10%, 100%; B − A pada argmax, MOP dan AUC pada f = 5%, 10%, 100%; B_W − A_W pada MOP; selisih hemat FLOPs B − A pada θ = 0,3 dan θ = 0,8 untuk semua fraksi, dengan dan tanpa bobot.

Deskriptif tanpa uji: latensi dan penghematan latensi; kriteria efisiensi proposal (hemat ≥ 25% FLOPs dan batas bawah CI dua tingkat selisih akurasi ≥ −3 poin) pada θ = 0,3 dan 0,8 untuk setiap kondisi.

## Cara menafsirkan, ditetapkan sebelumnya
* H11 didukung dan H12 tidak: pembobotan memperbaiki recall negatif tetapi bukan diskriminasi; konsisten dengan penjelasan prior kelas pada E2.
* H12 tidak didukung: hasil nol E2 tetap pada kontrol ambang yang lebih ketat.
* H12 didukung: kesimpulan E2 "transfer tidak membantu pada 10%" dipersempit menjadi "tidak membantu pada ambang argmax".
* H13 didukung: pengamatan E2 bahwa model transfer keluar lebih dini direplikasi pada seed yang sama dengan model dilatih ulang; ini bukan replikasi pada data independen, dan klaim efisiensi pada akurasi yang sama membutuhkan perbandingan terpisah.
* H13 tidak didukung: pengamatan E2 diperlakukan sebagai kebetulan seed atau data.
* Tidak ada analisis lain yang dilaporkan sebagai konfirmatori; analisis tambahan apa pun diberi label eksploratori.

## Keterbatasan yang akan dinyatakan
MOP memakai jumlah negatif sebenarnya pada himpunan uji (diagnostik orakel). Satu backbone, satu korpus target, satu sumber. Bobot kelas hanya dicoba pada skema seimbang tunggal. GPU tidak sepenuhnya deterministik, sehingga A_U dan B_U dapat berbeda sedikit dari E2. Latensi bergantung pada perangkat keras dan beban sistem.
