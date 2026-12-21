# E11 — Praregistrasi: konfirmasi kegagalan early exit XLM-R pada seed baru, dan uji gerbang validasi

Disusun 16 Desember 2026, SEBELUM E11 dijalankan pada GPU. Satu-satunya eksekusi sebelum ini adalah uji fungsi pada logit sintetis dan model mini di CPU. Bekukan berkas ini (catat MD5 berkas ini dan notebook) sebelum menjalankan, dan jangan ubah isinya setelah melihat hasil.

## Latar dan pengungkapan
* Pada E10 (Experiment 5 di naskah), early exit XLM-R pada θ = 0,8 menurunkan akurasi uji lebih dari 3 poin pada 20 dari 150 sel seed x kondisi. Penjelasannya (head layer 1 sampai 7 berada di tingkat acak, tetapi entropi ternormalisasi layer 2 hanya 0,76 sampai 0,80 sehingga aturan keluar di layer 2) disusun SESUDAH melihat hasil, dari akurasi per layer pada data UJI. Itu eksploratif.
* Aturan gerbang validasi (R1) dirancang sesudah melihat bahwa head dangkal berada di tingkat acak, jadi desainnya tidak buta. Yang konfirmatori adalah hasilnya pada seed yang belum pernah dijalankan. Seed 42, 123, 2024, 7 dan 99 tidak masuk analisis konfirmatori.
* Akurasi validasi per layer dan label validasi TIDAK tersimpan pada E10, sehingga aturan R1 tidak bisa diuji pada hasil E10 tanpa memakai data uji.
* Desain skrip dan aturan disusun dengan bantuan asisten AI (Claude); pernyataan penggunaan AI di naskah berlaku.

## Cakupan
Hanya kegagalan early exit XLM-R. E11 tidak menguji keuntungan transfer (H30 sampai H33) dan tidak menggantikan replikasi 2 dari 5 di Experiment 5; ia menjawab apakah kegagalan early exit adalah sifat seed dan kalibrasi head dangkal yang dapat dicegah dengan aturan berbasis validasi.

## Desain
* Model: xlm-roberta-base, satu head linear per layer, resep dan jadwal IDENTIK dengan lengan A (target saja, ditala dengan anggaran sama) di E10; lihat `e11_run.py` (satu-satunya tambahan: penyimpanan logit semua layer untuk validasi dan uji, label validasi, LR dan epoch terpilih).
* Kondisi (3): A|NX|80, A|NX|381, A|TW|381. Alasan: ketiganya gagal pada E10 (A|NX|80: 1 dari 5 seed; A|NX|381: 2 dari 5; A|TW|381: 1 dari 5), dan murah (waktu latih E10: sekitar 112, 160 dan 173 dtk per sel di T4).
* Seed konfirmatori (10): 11 sampai 20. Seed cek reproduksi (2): 2024 dan 99; hanya dilaporkan, tidak masuk keputusan. GPU tidak deterministik penuh, sehingga reproduksi persis tidak dijamin.
* Satuan inferensi adalah SEED, bukan sel: sel pada seed yang sama memakai inisialisasi head yang sama dan tidak bebas.

## Aturan keluar (semua dihitung dari logit tersimpan; pemilihan hanya memakai VALIDASI)
* **R0 (aturan awal):** keluar di layer pertama dengan entropi ternormalisasi ≤ θ, θ = 0,8 (titik gagal di E10). Referensi: θ = 0,3.
* **R1 (gerbang validasi; UTAMA):** layer l boleh jadi tempat keluar bila akurasi validasi head l ≥ akurasi validasi layer akhir − 0,05; layer akhir selalu boleh. θ = 0,8.
* **R2 (θ terkalibrasi; sekunder):** θ* = θ terbesar di {0,1; 0,3; 0,5; 0,8} yang akurasi validasinya ≥ akurasi validasi layer akhir − max(0,01; 1/n_validasi); bila tidak ada, tidak keluar dini.
* **R3 (R1 + R2; sekunder).**
* Ukuran hasil per sel: selisih akurasi uji terhadap layer akhir model yang sama (Δ); penghematan FLOPs = 1 − FLOPs relatif (rumus analitik E2). Sel "gagal" bila Δ < −3 poin. Seed "gagal" bila sedikitnya satu dari tiga kondisinya gagal. CI: bootstrap persentil 95% atas seed (10.000 resampel, seed acak 0), per kondisi.
* Ambang chance-level: p0 + 1,96·sqrt(p0(1−p0)/n_val), p0 = proporsi kelas mayoritas pada validasi.

## Hipotesis dan aturan keputusan
* **H-E1 (terulang):** pada 10 seed baru, aturan R0 (θ = 0,8) gagal pada sedikitnya 2 seed. Didukung bila ≥ 2 dari 10; selain itu tidak didukung. Laporkan proporsi dengan CI Wilson 95%.
* **H-E2 (mekanisme):** pada sel gagal R0, layer tempat keluar terbanyak berakurasi-validasi di tingkat acak pada ≥ 80% sel gagal, dan pada ≤ 20% sel tidak gagal. Dinilai pada tingkat sel (bergantung antar-kondisi satu seed; ini catatan keterbatasan). Tidak dapat diuji bila tidak ada sel gagal.
* **H-E3 (R1 aman dan berguna):** aman bila ≤ 1 dari 10 seed gagal dan batas bawah CI Δ ≥ −3 poin pada ketiga kondisi. Berguna bila penghematan rata-rata ≥ 25% pada ketiga kondisi (kriteria yang sama dengan naskah).

## Komitmen interpretasi (sebelum data)
1. H-E1 didukung, R1 aman dan berguna: kegagalan XLM-R adalah masalah kalibrasi head dangkal yang dapat dicegah dengan gerbang validasi. Naskah mengubah klaim "early exit aman hanya untuk mBERT" menjadi "aman untuk XLM-R hanya dengan gerbang validasi", dan menyebut E11 sebagai konfirmasi pra-terdaftar.
2. H-E1 didukung, R1 aman tetapi penghematan < 25%: "aman tetapi kurang bermanfaat"; klaim dilunakkan.
3. H-E1 didukung, R1 tidak aman: penjelasan chance-level tetap hipotesis; early exit XLM-R dinyatakan tidak aman pada resep ini.
4. H-E1 tidak didukung (< 2 dari 10 seed): kegagalan E10 dilaporkan sebagai ketidakstabilan seed dengan tingkatnya dan CI; tidak ada klaim mekanisme.
5. R2 dan R3 dilaporkan deskriptif dan tidak mengubah keputusan. Hasil apa pun dilaporkan dengan bobot yang sama; penyimpangan dari protokol dicatat.

## Keterbatasan yang diakui sebelum data
Validasi NusaX hanya 76 teks (satu teks = 1,3 poin), sehingga gerbang dan kalibrasi pada NX berderau; ini keadaan nyata penerapan, bukan kelalaian. Hanya satu backbone, satu resep, tiga kondisi, lengan target-saja; tidak menguji transfer. Sepuluh seed memberi CI lebar. Penghematan diukur dengan FLOPs analitik, bukan latensi.
