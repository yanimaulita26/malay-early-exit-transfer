# E11: konfirmasi pra-terdaftar kegagalan early exit XLM-R (J2)

Pra-registrasi `prereg_e11.md` disusun 16 Desember 2026 sebelum dijalankan di GPU. MD5 pra-registrasi dan semua berkas lain di folder ini ada di `MD5SUMS.txt` (periksa dengan `md5sum -c MD5SUMS.txt`).

Isi folder: pra-registrasi (`prereg_e11.md`), notebook Colab (`Eksperimen_E11_Konfirmasi_XLMR.ipynb`), kode (`e11_run.py`, `e11_analyze.py`, `e2c_core.py`), uji pada logit sintetis (`test_analyze.py`), logit semua layer per sel (`e11_out.zip`, 36 sel: 10 seed x 3 kondisi, ditambah seed ulang 2024 dan 99), tabel per sel (`e11_sel.csv`), ringkasan (`e11_ringkasan.csv`), dan keputusan menurut aturan pra-registrasi (`e11_keputusan.txt`).

Berkas `xlmr_s*_*.npz` di akar repositori adalah isi `e11_out.zip` yang sama persis; `e11_sel.csv`, `e11_ringkasan.csv` dan `e11_keputusan.txt` di akar juga salinan dari folder ini.

Mereproduksi analisis: ekstrak `e11_out.zip` ke satu folder, salin `e2c_core.py` dan `e11_analyze.py` ke folder itu, lalu jalankan `run_analysis_e11(outdir='.')` setelah mengatur `E11_BACKBONE`, `E11_CONDS`, `E11_SEEDS`, dan `E11_REPRO`. Hasil analisis ulang cocok dengan keluaran Colab (selisih 0).

Catatan: pelatihan GPU tidak deterministik penuh, sehingga melatih ulang tidak akan menghasilkan logit yang persis sama. Desain skrip dan aturan disusun dengan bantuan asisten AI (Claude); pernyataan penggunaan AI di naskah berlaku.
