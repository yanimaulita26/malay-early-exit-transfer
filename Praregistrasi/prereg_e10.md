# E10 — Praregistrasi: validasi lintas domain independen pada korpus tweet Indonesia (NusaX-ID ↔ TW), replikasi protokol E7 tanpa perubahan

Ditetapkan pada 14 Desember 2026, SEBELUM E10 dijalankan pada data nyata (satu-satunya eksekusi adalah uji fungsi pada data sintetis di CPU). Jangan diubah setelah melihat hasil E10.

## Alasan
Editor JOIV meminta validasi lintas domain independen yang lebih kuat. E7 hanya menguji satu pasangan domain (NusaX-ID ↔ ID-SMSA). E10 mengulang protokol E7 TANPA perubahan pada satu korpus ketiga yang independen (TW). Pertanyaan: apakah kesimpulan E7 (H30–H35) bereplikasi pada pasangan domain lain? E10 tidak menggantikan E7 dan tidak menjawab pertanyaan khusus bahasa Melayu (lihat Pembatasan).

## Pengungkapan (sebelum data)
* Hasil E5, E6 dan E7 sudah dilihat sebelum E10 dirancang. E10 BUKAN uji buta atas hasil itu: ia adalah replikasi dengan protokol yang sama. Tidak ada hipotesis, n, grid LR, jadwal epoch, seed atau kriteria yang disesuaikan setelah melihat E7. Satu-satunya perubahan terhadap kode E7 adalah konfigurasi (nama domain dan pasangan) dan pemuatan data.
* Data TW diperiksa secara deskriptif sebelum perancangan: jumlah baris per kelas, panjang teks, duplikat, tumpang tindih dengan NX dan ID-SMSA, dan puluhan contoh teks. Tidak ada model yang dijalankan pada TW. Pemeriksaan itu menunjukkan teks TW berisi bahasa Indonesia yang bercampur dengan Melayu dan bahasa daerah (mis. Jawa). Berkas tidak punya label bahasa.
* **Sumber TW** (berkas: `Indonesian_Sentiment_Twitter_Dataset_Labeled.csv`; MD5 `b0b65e1cabc8cb24f58fceb24323d0fa`). Berkas ini cocok dengan deskripsi dataset di makalah berikut (10.806 baris, tiga kelas, tweet berbahasa Indonesia), tetapi kecocokannya belum dibuktikan dengan membandingkan berkas asli:
  * Sitasi: R. Ferdiana, F. Jatmiko, D. D. Purwanti, A. S. T. Ayu, dan W. F. Dicka, "Dataset Indonesia untuk Analisis Sentimen (An Indonesian Dataset for Sentiment Analysis)," Jurnal Nasional Teknik Elektro dan Teknologi Informasi (JNTETI), vol. 8, no. 4, hlm. 334–339, 2019. Tautan unduh dari makalah: http://ugm.id/idsadataset.
  * Cara pengumpulan (menurut makalah): tweet ditarik lewat Twitter API (tweepy) dengan kata kunci kata fungsi bahasa Indonesia ("adalah", "yaitu", "juga", "seperti"), September–Desember 2018, 454.559 tweet mentah. Disaring manual dengan membaca sekilas (berbahasa Indonesia, termasuk bahasa daerah, ejaan baku) menjadi 10.806 tweet.
  * Cara pelabelan (menurut makalah): manual, tiga kelas (positif = 1, negatif = −1, netral = 0), dan penulis menyebutnya "manual dan subjektif". Makalah tidak menyebut jumlah pelabel, pedoman anotasi, atau kesepakatan antar-pelabel. Karena itu label TW diperlakukan sebagai label tunggal tanpa ukuran keandalan; ini dicatat sebagai keterbatasan.
  * Lisensi: artikel berlisensi CC BY-SA 4.0 menurut pemberitahuan jurnal, tetapi syarat penggunaan dataset sendiri tidak dinyatakan di makalah. Data TW dipakai hanya untuk analisis dan tidak diterbitkan ulang oleh penulis.
  * Tanggal akses: **[isi: tanggal Anda mengunduh berkas dari tautan di atas]**.
  * Catatan: dua kelas dipakai (negatif vs positif); kelas netral dibuang.

## Data
* **NX (NusaX-ID):** 381 latih, 76 validasi, 304 uji (netral dibuang), CC BY-SA 4.0; sama dengan E5 sampai E7.
* **TW:** berkas tab-separated, 10.806 baris, label −1/0/+1 (negatif 2.887; netral 5.327; positif 2.592). Netral dibuang (→ 5.479). Teks berulang setelah normalisasi huruf dan spasi dibuang seluruh salinannya, termasuk yang berlabel bertentangan (→ 4.895), lalu satu teks berpanjang kurang dari 3 karakter dibuang (→ **4.894: 2.531 negatif, 2.363 positif**). Pembagian berstrata, `train_test_split(random_state=42)`, 70/10/20: **3.425 latih (1.772 negatif), 490 validasi (253 negatif), 979 uji (506 negatif, 473 positif)**. Prior negatif 51,7%. Tidak ada teks yang sama antar-bagian, dan tidak ada yang sama dengan NX atau ID-SMSA (pencocokan persis setelah normalisasi). Berkas yang dipakai: `data_tw_E10.zip`.
* Pergeseran domain di sini tercampur dengan perbedaan panjang teks (TW paling banyak 140 karakter, rata-rata sekitar 82; NX rata-rata sekitar 172), register, campuran bahasa (Indonesia/Melayu/daerah) dan prior kelas (TW 51,7% negatif; NX 50,3% negatif pada dua kelas). Prior kelas dikendalikan oleh ukuran hasil utama (MOP), bukan oleh desain data.

## Model dan lengan (identik dengan E7)
Dua backbone: mBERT cased dan XLM-R base; satu head linear per layer, bobot loss keluar linear, tanpa pembobotan kelas; AdamW (wd 0,01), warm-up 0,1, batch 16, panjang 128, fp16, clipping 1,0; seed 42, 123, 2024, 7, 99. n target ∈ {20, 40, 80, 160, 381} (berstrata, bersarang per seed); model sumber memakai 381 teks (TW disubsampel berstrata per seed 381 dari 3.425), resep tetap, tidak ditala. Lengan A dan T ditala dengan anggaran sama (3 LR × 5 titik cek epoch; dipilih lewat F1-makro validasi domain target); lengan Af dan Tf resep tetap pada n = 40 dan 381; zero-shot dari model sumber. Dua arah: **NX→TW** dan **TW→NX**. Per seed dan backbone: 30 model terevaluasi.
* Catatan keadilan seperti E7: set validasi target (490 pada TW; 76 pada NX) lebih besar daripada data latih pada n kecil; berlaku sama untuk A dan T, sehingga T − A tetap adil, sedangkan angka mutlak lengan ditala pada n kecil optimistis.

## Ukuran hasil dan statistik
Identik dengan E7: F1-makro pada titik operasi yang disamakan (MOP; diagnostik prevalensi-orakel); sekunder F1 argmax, AUC, fraksi seed runtuh, hemat FLOPs (θ = 0,3 dan 0,8). Bootstrap berpasangan 2.000 resampel; CI dua tingkat seed + butir (lo2, hi2) sebagai CI utama; hanya seed lengkap yang dipakai (minimal 3); Holm di dalam tiap keluarga hipotesis.

## Hipotesis UTAMA dan aturan keputusan (identik dengan E7; per backbone)
* **H30:** T − A pada n = 40, per arah (NX→TW dan TW→NX). "Membantu" bila lo2 > 0 dan p_Holm < 0,05; "merugikan" bila hi2 < 0 dan p_Holm < 0,05; selain itu "tidak terbukti".
* **H31:** rata-rata T − A atas dua arah pada n = 381. "Ekuivalen" bila seluruh CI dua tingkat berada dalam ±0,02; "membantu" bila lo2 > 0; "merugikan" bila hi2 < −0,02; selain itu "tidak meyakinkan".
* **H32:** rata-rata [keuntungan ditala − keuntungan resep tetap] pada n = 40. "Penalaan mengecilkan keuntungan" bila hi2 < 0; "memperbesar" bila lo2 > 0.
* **H33:** kemiringan OLS keuntungan gabungan terhadap log₂(n), lima titik. "Menurun seiring n" bila hi2 < 0.
* **H34:** rata-rata selisih hemat FLOPs pada θ = 0,8, T − A, n = 40. "Menambah penghematan" bila lo2 > 0; "mengurangi" bila hi2 < 0.
* **H35 (backbone; Holm atas dua):** H35a = keuntungan gabungan n = 40 (XLM-R − mBERT); H35b = F1-makro target-saja ditala (XLM-R − mBERT), rata-rata dua target, n = 381.

## Kriteria replikasi (ditetapkan sebelum data)
Untuk H30 sampai H34, per backbone: **bereplikasi** bila kategori keputusan E10 sama dengan kategori E7 untuk hipotesis dan backbone itu (untuk H30, dinilai per arah gabungan: kategori sama pada kedua arah); **tidak bereplikasi** bila kategorinya berbeda. Tidak ada p-nilai atau kontras formal antara E10 dan E7: perbandingan keduanya deskriptif (target, prior, ukuran uji dan komposisi bahasa berbeda). Hasil tidak bereplikasi dilaporkan dengan bobot yang sama dan dibahas sebagai batas generalisasi, bukan dibuang.

## Cara membaca hasil (komitmen sebelum data)
* Mayoritas H30–H34 bereplikasi pada kedua backbone: temuan E7 tidak khusus pada satu pasangan domain.
* H30 atau H31 tidak bereplikasi: besarnya keuntungan transfer bergantung pada pasangan domain, dan naskah menuliskannya sebagai keterbatasan.
* Hasil nol atau negatif dilaporkan dengan bobot yang sama. Penyimpangan dari protokol dicatat sebagai penyimpangan.

## Pembatasan yang diakui sebelum data
Domain independen terhadap NX dan ID-SMSA, tetapi **tidak spesifik Melayu**: TW didominasi bahasa Indonesia dan campuran bahasa tidak berlabel, sehingga E10 tidak menjawab apakah hasil berlaku pada korpus Melayu dari genre lain. Cara pelabelan TW tidak diaudit di sini (derau label mungkin lebih besar daripada NX; lihat audit label Malay pada naskah). Teks TW pendek (paling banyak 140 karakter), kemungkinan terpotong oleh sumbernya. Pergeseran domain tercampur dengan panjang, register, campuran bahasa dan prior. Model sumber tidak ditala; grid LR tiga titik adalah anggaran terbatas; lima seed menghasilkan CI dua tingkat yang lebar; dua backbone saja; E10 bukan uji buta atas E7.

## Perkiraan komputasi
GPU: T4 (atau setara). Waktu pelatihan yang tercatat pada hasil E7 yang tersimpan: 34,2 menit per seed untuk mBERT dan 41,5 menit untuk XLM-R, atau sekitar 6,3 jam untuk lima seed dua backbone. Waktu evaluasi tidak termasuk dalam angka itu, dan set validasi serta uji TW sekitar dua kali lebih besar daripada ID-SMSA. **Perkiraan untuk E10: sekitar 7 sampai 9 jam waktu nyata di T4 (belum terukur)**, dibagi ke beberapa sesi: mBERT dulu (sekitar 3 sampai 4 jam), lalu XLM-R (sekitar 4 sampai 5 jam). Blok yang selesai dilewati otomatis saat dijalankan ulang.
