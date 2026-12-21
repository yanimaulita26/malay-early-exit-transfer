# E11: konfirmasi pra-terdaftar kegagalan early exit XLM-R (J2)

Pra-registrasi `prereg_e11.md` disusun 16 Desember 2026 sebelum dijalankan di GPU. MD5 pra-registrasi dan semua berkas kode ada di `MD5SUMS.txt`.

Isi folder ini: notebook Colab (`Eksperimen_E11_Konfirmasi_XLMR.ipynb`), kode (`e11_run.py`, `e11_analyze.py`, `e2c_core.py`), uji pada logit sintetis (`test_analyze.py`), pra-registrasi (`prereg_e11.md`), dan `MD5SUMS.txt`.

Hasilnya ada di akar repositori, bukan di folder ini:
- `xlmr_s*_*.npz`: logit semua layer per sel (36 sel: 10 seed x 3 kondisi, ditambah seed ulang 2024 dan 99).
- `e11_sel.csv`: tabel per sel.
- `e11_ringkasan.csv`: ringkasan.
- `e11_keputusan.txt`: keputusan menurut aturan pra-registrasi.

Mereproduksi analisis: salin `e2c_core.py` dan `e11_analyze.py` ke folder yang berisi berkas `xlmr_s*_*.npz` (akar repositori), lalu jalankan `run_analysis_e11(outdir='.')` setelah mengatur `E11_BACKBONE`, `E11_CONDS`, `E11_SEEDS`, dan `E11_REPRO`. Hasil analisis ulang cocok dengan keluaran Colab (selisih 0).

Catatan: pelatihan GPU tidak deterministik penuh, sehingga melatih ulang tidak akan menghasilkan logit yang persis sama. Desain skrip dan aturan disusun dengan bantuan asisten AI (Claude); pernyataan penggunaan AI di naskah berlaku.
