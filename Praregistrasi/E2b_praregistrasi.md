# E2b — Praregistrasi (perluasan E2, Jurnal 2)

Ditetapkan pada 11 Oktober 2026, SEBELUM E2b dijalankan. Hasil E2 (lima seed) sudah diketahui; E2b dirancang untuk menjawab keberatan yang paling mungkin dari penelaah, yaitu data sumber E2 kecil (381 teks) dan berdomain beda dari data target. Jangan diubah setelah melihat hasil E2b.

## Latar belakang (hasil E2, bukan hasil E2b)
Pada E2, transfer dari NusaX Indonesia atau Inggris tidak menaikkan F1-makro Melayu pada fraksi 10% atau lebih (B − A = +0,002; CI95 dua tingkat [−0,027; +0,034]). Kenaikan pada fraksi 5% sama besar untuk semua sumber, sehingga bukan efek bahasa.

## Data
* Target: Melayu, pembagian dan 735 teks uji identik dengan E2.
* Sumber NusaX Indonesia: 381 teks latih (192 negatif, 189 positif), biner.
* Sumber IndoFinSent (Siqi Lv, V1, Science Data Bank, 2025, DOI 10.57760/sciencedb.31366, CC BY-NC-SA 4.0): 2.000 baris, 1.382 judul unik, 1.021 judul biner unik (729 positif, 292 negatif) setelah netral dan duplikat dibuang; dibagi 80:20 berstrata (random_state = 42): 816 latih (583 positif, 233 negatif) dan 205 validasi. Data uji sumber tidak dipakai.
* Perbedaan yang diketahui: IndoFinSent berdomain berita keuangan, hampir seluruhnya tentang satu bank (BRI), berjudul pendek (±9 kata) dan tidak seimbang (71% positif). Data NusaX seimbang. Data ini hanya berbahasa Indonesia; tidak ada padanan Inggris (tidak diterjemahkan mesin).

## Kondisi (resep pelatihan identik dengan E2; 5 seed 42, 123, 2024, 7, 99)
A: hanya Melayu (jangkar yang diulang). S25, S50, S100: sumber NusaX Indonesia 25%, 50%, 100% (95, 190, 381 teks; berstrata per seed). F381: IndoFinSent 381 teks berstrata (ukuran sama dengan S100, domain beda). F816: seluruh data latih IndoFinSent. Fraksi Melayu f ∈ {0 (zero-shot), 5%, 10%}; A tidak punya f = 0.

## Hipotesis dan keputusan (F1-makro, kedalaman penuh, keputusan argmax)
Titik akhir UTAMA (koreksi Holm atas dua):
* **H5 (sumber sedomain dan lebih besar membantu).** F816 − A pada f = 10%. Didukung bila batas bawah CI95 dua tingkat (seed dan butir uji) > 0.
* **H6 (ukuran sumber, kurva dosis-respons).** S100 − S25 pada f = 10%. Didukung bila batas bawah CI95 dua tingkat > 0.

Sekunder (Holm atas seluruh kontras sekunder; ditulis lengkap di kode, 18 kontras): H5 pada f = 5% dan untuk F381, S100, S25, S50 terhadap A (S100 − A adalah replikasi H1 E2); H6 pada f = 5%; H7 (domain pada ukuran sama) F381 − S100 pada f ∈ {0, 5%, 10%}; H8 (ukuran dalam domain) F816 − F381 pada f ∈ {0, 5%, 10%}; H9 recall kelas negatif F816 − A dan S100 − A pada f = 10%.

**H10 (efisiensi tetap bertahan, deskriptif).** Early exit θ = 0,3 pada A, S100, dan F816 dengan f = 10%: hemat ≥ 25% FLOPs dengan batas bawah CI95 dua tingkat selisih akurasi ≥ −3 poin. (Pada E2, A dan B pada f = 10% hanya menghemat 7% dan 13%, jadi kegagalan di sini diperkirakan; hasilnya dilaporkan apa adanya.)

## Cara menafsirkan, ditetapkan sebelumnya
* H5 didukung: transfer dari sumber sedomain membantu; kesimpulan E2 "transfer tidak membantu" dipersempit menjadi "tidak membantu bila sumber kecil dan beda domain".
* H5 tidak didukung: hasil nol E2 diperkuat terhadap keberatan domain dan ukuran. Dilaporkan sebagai temuan, bukan kegagalan.
* H5 didukung tetapi F381 − S100 (H7) juga positif: perbaikan dikaitkan dengan domain, bukan ukuran; bila F816 − F381 (H8) positif: dikaitkan dengan ukuran. Kedua-duanya dilaporkan, tanpa klaim sebab-akibat di luar perbandingan itu.
* Tidak ada analisis lain yang akan dilaporkan sebagai konfirmatori; analisis tambahan apa pun diberi label eksploratori.

## Keterbatasan yang akan dinyatakan
IndoFinSent sempit (satu entitas), kecil (816 latih), tidak seimbang, dan hanya Indonesia; domain berita Melayu belum tentu berita keuangan; perbandingan Indonesia vs Inggris tidak diulang; GPU tidak sepenuhnya deterministik, sehingga A dan S100 hasil E2b dapat berbeda sedikit dari E2.
