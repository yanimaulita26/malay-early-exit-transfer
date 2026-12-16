# Hasil ringkasan J2 / Summary result files for J2

Each CSV regenerates a manuscript table without retraining. Files / Berkas:

| Experiment (manuscript) | Files |
|---|---|
| Exp 1 (E2c, Malay) | e2c_kontras, e2c_dinamis, e2c_tabel_kondisi |
| Exp 2 (E6) | e6_mbert_*, e6_xlmr_*, e6_kontras_backbone |
| Exp 3 (E7) | e7_mbert_*, e7_xlmr_*, e7_kontras_backbone |
| E6M (sensitivity) | e6m_mbert_*, e6m_xlmr_*, e6m_kontras_backbone |
| Exp 5 (E10) | e10_mbert_*, e10_xlmr_*, e10_kontras_backbone |
| Table IX (post hoc decision rules, exploratory) | oprule_ringkasan.csv |
| TW label audit | audit_TW/*_tanpa_teks.csv (tweet texts removed; IDs and labels only) |

Suffixes: `_kontras` = pre-specified contrasts (estimate, 95% CI, Holm p); `_dinamis` = early-exit results (FLOPs saving, accuracy change, pass/fail); `_tabel_kondisi` = per-condition values.
Experiment 4 (E9, label propagation) is not included here.
The tweet corpus (Ferdiana et al., 2019) has no licence, so its texts are not redistributed.
