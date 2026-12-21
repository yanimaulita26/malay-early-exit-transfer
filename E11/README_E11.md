# Paket E11: konfirmasi pra-terdaftar kegagalan early exit XLM-R

Isi
- `prereg_e11.md`: hipotesis, aturan keputusan, komitmen interpretasi. Bekukan (catat MD5) sebelum menjalankan.
- `Eksperimen_E11_Konfirmasi_XLMR.ipynb`: notebook Colab/Kaggle (T4). Sel Langkah 1 sampai 9 sama dengan E10 (uji kompatibilitas wajib lolos); sel E11 ada di Langkah 10 sampai 12.
- `kode/e11_run.py`, `kode/e11_analyze.py`: kode yang sama dengan sel notebook (untuk audit). `kode/test_analyze.py` dan `kode/e2c_core.py`: uji analisis pada logit sintetis (CPU).

Cara menjalankan
1. Siapkan enam CSV yang sama seperti E10 (tiga NusaX-ID, tiga TW).
2. Buka notebook di GPU T4 dan jalankan dari atas. Uji kompatibilitas harus lolos.
3. `run_e11(E11_SEEDS)` melatih 10 seed x 3 kondisi (sekitar 7,5 menit pelatihan per seed menurut waktu E10, ditambah evaluasi yang belum terukur; perkirakan sekitar 1,5 sampai 2 jam). Aman diulang: blok yang sudah ada dilewati, dan cadangan Drive dipulihkan.
4. `run_e11(E11_REPRO)` opsional (seed 2024 dan 99).
5. Langkah 11 mencetak keputusan. Unduh `e11_out.zip`, `e11_sel.csv`, `e11_ringkasan.csv`, `e11_keputusan.txt` dan nama GPU, lalu kirim ke asisten untuk ditulis ke naskah.

Yang telah diuji (CPU, tanpa GPU): analisis pada logit sintetis (sel runtuh terdeteksi oleh R0 dan dicegah oleh R1; mekanisme chance-level terdeteksi), dan jalur pelatihan sampai penyimpanan dengan model mini (termasuk lanjut otomatis). Yang belum diuji: pelatihan nyata pada GPU, dan hasil nyata apa pun.
Catatan: lengan "LR lebih rendah" tidak dibuat sebagai lengan terpisah karena LR 1e-5 sudah ada di grid penalaan; LR terpilih dicatat dan dilaporkan secara deskriptif.
