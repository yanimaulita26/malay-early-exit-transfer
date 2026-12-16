# E7 — Praregistrasi: pergeseran domain dalam satu bahasa (Indonesia): NusaX-ID ↔ ID-SMSA, dengan baseline ditala dan kurva ukuran data

Ditetapkan pada 11 Oktober 2026, SEBELUM E7 dijalankan pada data nyata (satu-satunya eksekusi sebelumnya adalah uji fungsi pada data sintetis di CPU) dan SEBELUM hasil E6 diketahui (E6 belum dijalankan pada data nyata saat dokumen ini ditulis). Jangan diubah setelah melihat hasil E7.

## Pengungkapan
Hasil E5 sudah dilihat sebelum E6 dan E7 dirancang (lihat prereg_e6.md). Desain E7 sengaja memakai protokol E6 tanpa perubahan, sehingga E7 tidak dibentuk oleh hasil E6. Tidak ada angka E7 yang diketahui saat dokumen ini ditulis. Hipotesis di bawah adalah uji konfirmatif atas pertanyaan yang diajukan setelah E5; arah yang diharapkan tidak dinyatakan lebih kuat daripada aturan keputusan.

## Pertanyaan
(1) Bila bahasa tetap (Indonesia) tetapi domain berbeda, apakah transfer antardomain menaikkan F1-makro pada data target sangat sedikit setelah baseline target-saja ditala dengan anggaran yang sama? (2) Pada ukuran data target berapa keuntungan menghilang? (3) Bagaimana besarnya dibandingkan secara deskriptif dengan pergeseran bahasa pada E6 (tanpa kontras formal lintas eksperimen)?

## Data
* **NX (NusaX-ID):** 381 latih, 76 validasi, 304 uji (netral dibuang), lisensi CC BY-SA 4.0; sama dengan E5/E6. Domain: kalimat umum (ulasan dan media sosial).
* **SM (ID-SMSA):** tweet saham Indonesia (Bina Nusantara University; Mendeley Data; **CC BY 4.0**; sitasi sesuai halaman Mendeley). Netral dibuang (3.288 → 2.555), duplikat (setelah normalisasi huruf dan spasi) dibuang (→ 2.524; tidak ada duplikat berlabel bertentangan). Pembagian berstrata, seed 42: **1.766 latih (545 negatif), 253 validasi (78 negatif), 505 uji (156 negatif)**. Prior negatif sekitar 31%. Penanda anonimisasi `[USERNAME]`, `[URL]`, `[HASHTAG]` dibiarkan apa adanya. Terjemahan Inggris dalam berkas sumber TIDAK dipakai di E7.
* Pergeseran domain di sini tercampur dengan perbedaan panjang teks (SM rata-rata sekitar 135 karakter; panjang NX akan dilaporkan dari data), kosakata khusus keuangan, register, dan prior kelas. Hanya bahasa yang dipegang tetap. Prior kelas dikendalikan oleh ukuran hasil utama (MOP), bukan oleh desain data.

## Model dan lengan (identik dengan E6)
Dua backbone: mBERT cased dan XLM-R base; satu head linear per layer, bobot loss keluar linear, tanpa pembobotan kelas; AdamW (wd 0,01), warm-up 0,1, batch 16, panjang 128, fp16, clipping 1,0; seed 42, 123, 2024, 7, 99. Ukuran data latih target n ∈ {20, 40, 80, 160, 381} (berstrata, bersarang per seed; pada NX n = 381 adalah seluruh data latih, pada SM subsampel 381 dari 1.766).
* **A(t, n)** dan **T(s→t, n)** (DITALA, anggaran sama): 3 LR {1e-5, 2e-5, 5e-5} × 5 titik cek epoch; epoch(n) = min(60, maks(10, ⌈160 / ⌈n/16⌉⌉)); dipilih lewat F1-makro validasi (kepala akhir, argmax) pada set validasi domain target; seri → LR terkecil lalu epoch paling awal; inisialisasi identik antar-LR.
* **Af, Tf** (resep tetap, 5 epoch, LR 2e-5; n = 40 dan 381): jembatan ke E5.
* **Model sumber:** resep tetap, 381 teks (SM disubsampel berstrata per seed 381 dari 1.766); tidak ditala. **Zero-shot** dievaluasi dari model sumber.
* Dua arah: **NX→SM** dan **SM→NX**. Per seed dan backbone: 30 model terevaluasi (10 A, 4 Af, 2 zero-shot, 10 T, 4 Tf).
* Catatan keadilan: set validasi target (76 pada NX, 253 pada SM) lebih besar daripada data latih pada n kecil; berlaku sama untuk A dan T, sehingga T − A tetap adil, sedangkan angka mutlak lengan ditala pada n kecil optimistis.

## Ukuran hasil dan statistik
Seperti E6: ukuran utama F1-makro pada titik operasi yang disamakan (MOP; diagnostik prevalensi-orakel); sekunder F1 argmax, AUC, fraksi seed runtuh, hemat FLOPs (θ = 0,3 dan 0,8). Bootstrap berpasangan 2.000 resampel; CI dua tingkat seed + butir (lo2, hi2) sebagai CI utama; resampel butir bersama per target; hanya seed lengkap yang dipakai (minimal 3); Holm di dalam tiap keluarga hipotesis, bukan antar hipotesis.

## Hipotesis UTAMA dan aturan keputusan (keuntungan ditala, MOP; per backbone)
* **H30:** T − A pada n = 40, per arah (NX→SM dan SM→NX). "Transfer membantu" bila lo2 > 0 dan p_Holm (dua arah) < 0,05; "merugikan" bila hi2 < 0 dan p_Holm < 0,05; selain itu "tidak terbukti".
* **H31:** rata-rata T − A atas dua arah pada n = 381. "Ekuivalen" bila seluruh CI dua tingkat berada dalam ±0,02; "membantu" bila lo2 > 0; "merugikan" bila hi2 < −0,02; selain itu "tidak meyakinkan".
* **H32:** rata-rata [keuntungan ditala − keuntungan resep tetap] pada n = 40. "Penalaan mengecilkan keuntungan" bila hi2 < 0; "memperbesar" bila lo2 > 0.
* **H33:** kemiringan OLS keuntungan gabungan terhadap log₂(n), lima titik. "Menurun seiring n" bila hi2 < 0.
* **H34:** rata-rata selisih hemat FLOPs pada θ = 0,8, T − A, n = 40. "Menambah penghematan" bila lo2 > 0; "mengurangi" bila hi2 < 0.
* **H35 (backbone; Holm atas dua):** H35a = keuntungan gabungan n = 40 (XLM-R − mBERT); H35b = F1-makro target-saja ditala (XLM-R − mBERT), rata-rata dua target, n = 381.

## Sekunder / eksploratif
Kurva keuntungan per n dan per arah (MOP, argmax, AUC); keuntungan resep tetap; efek penalaan (A − Af, T − Tf); zero-shot vs A ditala pada n ≤ 40; hemat FLOPs pada n = 381; tabel pilihan LR/epoch. **Perbandingan dengan E6 (pergeseran bahasa) hanya deskriptif:** target, prior, dan ukuran uji berbeda, sehingga tidak ada kontras atau p-nilai lintas eksperimen.

## Cara membaca hasil (komitmen sebelum data)
* H30 didukung pada kedua arah dan H32 tidak didukung: transfer antardomain membantu secara substantif pada data sangat sedikit.
* H30 tidak didukung dan H32 didukung: keuntungan antardomain adalah artefak baseline yang kurang ditala.
* H31 ekuivalen dan H33 didukung: keuntungan menurun menuju nol seiring ukuran data.
* Hasil nol atau negatif dilaporkan dengan bobot yang sama. Tidak ada hipotesis, n, grid, atau kriteria yang diubah setelah hasil dilihat; penyimpangan dicatat sebagai penyimpangan.

## Pembatasan yang diakui sebelum data
Satu bahasa dan satu tugas; SM adalah domain sempit (saham), dan cara pelabelan oleh pembuat dataset tidak diaudit di sini; pergeseran domain tercampur dengan panjang teks dan prior; SM penuh (1.766) tidak dipakai pada lengan ditala; model sumber tidak ditala; grid LR tiga titik adalah anggaran terbatas ("ditala", bukan "optimal"); lima seed menghasilkan CI dua tingkat yang lebar; dua backbone saja.

## Perkiraan komputasi
Sekitar 30 model per seed per backbone, kira-kira sepertiga beban E6 (sekitar 30–35 menit per seed per backbone di T4; perkiraan, belum terukur di GPU).
