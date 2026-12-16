# E6M — Praregistrasi: keuntungan transfer antarbahasa ke bahasa Melayu bila baseline target-saja ditala dengan anggaran yang sama (ID→MS dan EN→MS; mBERT dan XLM-R)

Ditetapkan pada 26 Oktober 2026, SEBELUM ada kontras E6 atau E6M yang dihitung pada data nyata. Jangan diubah setelah melihat hasil.

## Status: E6M adalah himpunan bagian E6 yang diprioritaskan, bukan eksperimen baru
E6 penuh (praregistrasi `prereg_e6.md`, 6 pasangan, 3 target, 5 seed, 69 model per seed per backbone, perkiraan 13–14 jam di T4) terlalu lama untuk sesi Colab yang sering terputus. E6M menjalankan **bagian E6 yang paling relevan dengan Jurnal 2 (bahasa Melayu sebagai target)** dengan prosedur pelatihan, grid, data, seed, dan aturan keputusan yang **identik** dengan E6. Setiap blok E6M adalah blok E6 yang sama (kunci, subset data, seed, dan kode pelatihan sama); hasil E6 yang sudah selesai boleh disalin ke berkas E6M dan dipakai ulang.

**Pengungkapan (wajib dilaporkan di makalah):**
1. E6M diputuskan **setelah E6 dimulai** dan karena alasan waktu komputasi, bukan karena hasil. Pencatatan per-model di layar selama E6 berjalan (akurasi, F1, AUC per model) mungkin sudah dilihat penulis; **tidak ada kontras, interval, atau uji hipotesis E6 yang dihitung** sebelum dokumen ini ditetapkan. Pemilihan target Melayu didasarkan pada judul dan fokus Jurnal 2 (bahasa Melayu berdaya rendah), bukan pada pola hasil.
2. E6M dirancang **setelah hasil E5 dan E7 diketahui** (lihat prereg E6 dan E7). Arah hipotesis sebagian berasal dari pola itu; E6M adalah uji konfirmatif atas hipotesis yang dibangkitkan dari E5/E7, bukan replikasi independen.
3. Karena hanya pasangan bertarget Melayu yang dijalankan, **kesimpulan E6M tidak berlaku untuk pasangan ID↔EN dan target ID/EN**. H27 E6 (pasangan paralel) dan tiga target pada H28b tidak diuji. Bila E6 penuh kelak dilanjutkan, hasilnya dilaporkan sebagai eksploratif tambahan, dan tidak mengubah keputusan E6M.

## Pertanyaan
(1) Setelah target-saja dan transfer mendapat anggaran penalaan yang SAMA, apakah transfer dari Indonesia atau Inggris tetap menaikkan F1-makro pada data Melayu yang sangat sedikit? (2) Pada ukuran data berapa keuntungan menghilang? (3) Seberapa besar keuntungan resep tetap berasal dari baseline yang kurang ditala? (4) Apakah early exit tetap memenuhi kriteria efisiensi pada kedua backbone?

## Data
Identik dengan E6: Indonesia dan Inggris dari NusaX (381 latih, 76 validasi, 304 uji; netral dibuang) sebagai sumber; Melayu 2.644 latih, 294 validasi, 735 uji (258 negatif) sebagai target. Pembagian identik dengan E1/E2/E5/E6.

## Model dan lengan (identik dengan E6)
Dua backbone: mBERT cased dan XLM-R base (head linear per layer, bobot loss keluar linear, tanpa bobot kelas; AdamW, wd 0,01, warm-up 0,1, batch 16, panjang 128, fp16, clipping 1,0). **Seed 42, 123, 2024** (tiga seed pertama E6). Ukuran data latih target n ∈ {20, 40, 80, 160, 381} (berstrata, bersarang per seed; Melayu disubsampel dari 2.644).
* **A(MS, n)**: target saja, ditala. **T(s→MS, n)**, s ∈ {ID, EN}: sumber → target, ditala. Anggaran penalaan sama: 3 LR {1e-5, 2e-5, 5e-5} × 5 titik cek epoch; epoch(n) = min(60, maks(10, ⌈160/⌈n/16⌉⌉)); pemilih F1-makro validasi (kepala akhir, argmax) pada validasi Melayu; seri → LR terkecil lalu epoch paling awal; uji tidak dipakai untuk memilih.
* **Af(MS, n)** dan **Tf(s→MS, n)** (resep tetap 5 epoch, LR 2e-5; hanya n = 40 dan 381). Model sumber dilatih satu kali per (sumber, seed, backbone) dengan resep tetap pada 381 teks; zero-shot dievaluasi dari model sumber.
* Per seed dan backbone: **23 model** (5 A, 2 Af, 2 zero-shot, 10 T, 4 Tf).

## Ukuran hasil dan statistik (identik dengan E6)
Utama: F1-makro pada titik operasi yang disamakan (MOP; diagnostik prevalensi-orakel, bukan aturan penerapan). Sekunder: F1 argmax, AUC, fraksi seed yang runtuh, hemat FLOPs (θ = 0,3 dan 0,8), verifikasi pemotongan nyata. Keuntungan transfer = T − A (ditala) atau Tf − Af (resep tetap). Bootstrap berpasangan 2.000 resampel; **CI dua tingkat seed + butir (lo2, hi2) sebagai CI utama**; indeks butir dibagi bersama; hanya seed lengkap yang dipakai; Holm di dalam tiap keluarga. **Dengan tiga seed, CI dua tingkat akan lebar; ini dibaca apa adanya, dan hasil yang tidak meyakinkan tidak ditafsirkan sebagai ketiadaan efek.**

## Hipotesis UTAMA dan aturan keputusan (per backbone; ditala, MOP kecuali dinyatakan lain)
* **H23:** T − A pada n = 40 untuk tiap pasangan (ID→MS, EN→MS). Didukung bila lo2 > 0 dan p_Holm (dua pasangan) < 0,05; "merugikan" bila hi2 < 0 dan p_Holm < 0,05; selain itu "tidak terbukti".
* **H24:** rata-rata T − A atas dua pasangan pada n = 381. "Ekuivalen" bila seluruh CI dua tingkat berada dalam ±0,02; "membantu" bila lo2 > 0; "merugikan" bila hi2 < −0,02; selain itu "tidak meyakinkan".
* **H25:** rata-rata [keuntungan ditala − keuntungan resep tetap] atas dua pasangan pada n = 40. Didukung bila hi2 < 0; "memperbesar" bila lo2 > 0.
* **H26:** kemiringan OLS keuntungan gabungan terhadap log₂(n) atas lima titik. Didukung bila hi2 < 0.
* **H28 (Holm atas dua):** H28a = keuntungan transfer gabungan pada n = 40 (XLM-R − mBERT); H28b = F1-makro target-saja Melayu ditala (XLM-R − mBERT), n = 381. Didukung bila lo2 > 0 (atau hi2 < 0 untuk arah sebaliknya) dan p_Holm < 0,05.
* **H29:** rata-rata selisih hemat FLOPs θ = 0,8, T − A, dua pasangan, n = 40. "Menambah penghematan" bila lo2 > 0; "mengurangi" bila hi2 < 0. Kriteria proposal (hemat ≥ 25% dan batas bawah selisih akurasi ≥ −3 poin) dilaporkan deskriptif pada n = 40 dan 381.
* **Dihapus dari E6:** H27 (pasangan paralel ID↔EN), karena pasangan itu tidak dijalankan.

## Sekunder / eksploratif
Sama dengan E6 (kurva keuntungan per n untuk MOP/argmax/AUC dan per pasangan; keuntungan resep tetap; efek penalaan A − Af dan T − Tf; zero-shot dibanding A ditala; selisih backbone per n; hemat FLOPs pada n = 381; tabel LR/epoch; fraksi runtuh). Holm sebagai satu keluarga "sekunder".

## Aturan jumlah seed (mencegah penghentian opsional)
Analisis utama memakai tiga seed (42, 123, 2024) untuk kedua backbone. Seed 7 dan 99 boleh ditambahkan **hanya bila keputusannya dibuat sebelum analisis pertama dijalankan**, dengan mengubah `SEEDS` di konfigurasi; setelah analisis pertama dijalankan, jumlah seed tidak diubah. Bila satu backbone tidak selesai tiga seed, backbone itu dilaporkan sebagai "belum memadai" (tanpa kesimpulan), bukan dianalisis dengan dua seed.

## Cara membaca hasil (komitmen sebelum data)
* H23 didukung dan H25 tidak didukung: transfer membantu pada data Melayu sangat sedikit secara substantif, bukan artefak baseline.
* H23 tidak didukung dan H25 didukung: keuntungan resep tetap adalah artefak baseline yang kurang ditala (pola yang sudah terlihat pada mBERT di E7 untuk domain, sehingga ini bukan prediksi yang mengejutkan).
* H24 ekuivalen dan H26 didukung: keuntungan menurun menuju nol seiring ukuran data.
* Hasil nol atau negatif dilaporkan dengan bobot yang sama. Tidak ada hipotesis, kontras, n, grid, atau kriteria yang diubah setelah hasil dilihat; penyimpangan dicatat.

## Pembatasan
Semua pembatasan E6 berlaku (model sumber tidak ditala; satu ukuran sumber; satu tugas; pergeseran bahasa tercampur dengan pergeseran domain karena Melayu berupa berita dan NusaX ulasan/media sosial; Melayu penuh tidak diulang pada lengan ditala; grid terbatas sehingga "baseline ditala" bukan "baseline optimal"; validasi kecil menimbulkan derau seleksi yang sama untuk kedua lengan). Tambahan E6M: hanya target Melayu dan dua sumber; hanya tiga seed; dua pasangan membuat Holm dan kontras gabungan bertumpu pada dua pasangan yang berbagi target dan indeks butir yang sama (bukan sampel independen).

## Perkiraan komputasi
Perkiraan dari waktu pelatihan E7 pada T4 (belum diukur pada data Melayu, yang punya validasi 294 dan uji 735 sehingga evaluasi lebih lama): sekitar 26 menit (mBERT) dan 31 menit (XLM-R) pelatihan per seed, ditambah evaluasi; kira-kira 2–2,5 jam per backbone untuk tiga seed. E6 penuh diperkirakan 6,4 jam (mBERT) dan 7,8 jam (XLM-R) untuk lima seed.
