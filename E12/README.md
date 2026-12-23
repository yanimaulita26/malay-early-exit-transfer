# E12: target-language encoders versus tuned cross-lingual transfer (Malay)

This folder supports Experiment 12 (E12) of the J2 manuscript, "Cross-lingual transfer for Malay sentiment classification: class priors and tuned baselines". E12 is the only experiment in the paper that compares transfer with encoders pretrained on the target language.

## Question

Do two BERT-base encoders pretrained on Malay or Indonesian text, fine-tuned on Malay data alone, match tuned XLM-R transfer from Indonesian to Malay?

## Design (as specified before the run)

- Encoders: EM = `mesolitica/bert-base-standard-bahasa-cased`; EI = `indobenchmark/indobert-base-p1`. Both are BERT-base, 12 layers, hidden size 768, multi-exit as in the main experiments.
- Data: the same Malay news corpus and splits as the main experiments. Malay-only training, n = 40 and n = 381.
- Seeds: 42, 123, 2024, 7, 99 (five per arm).
- Reference arm T: tuned XLM-R trained on Indonesian, then on Malay (the E6M reference; seeds 42, 123, 2024 only).
- Tuning: the same grid as the main experiments (3 learning rates x 5 checkpoints), selected on validation data.
- Primary metric: macro-F1 at the oracle prevalence-matched operating point (MOP), a diagnostic that is not deployable.
- Decision rule: four hypotheses, 98.75% intervals (0.05/4), equivalence margin +-0.02.

## Files

| File | Content |
|---|---|
| `prereg_e12.md` | Specification written by the authors before the run, with two amendments (section 9) |
| `Eksperimen_E12_PembandingEncoderBahasaTarget.ipynb` | Colab notebook that trains the 20 models and computes the contrasts |
| `results_e12_bahasa.json`, `results_e12_indobert.json` | Raw per-model results (logits and metrics) for EM and EI |
| `e12_arsitektur.json` | Architecture and tokenizer facts recorded by the notebook |
| `e12_nilai_mutlak.csv` | Absolute MOP, argmax and AUC per arm and size |
| `e12_kontras_utama.csv` | The four pre-specified paired contrasts |
| `e12_kontras_sekunder.csv` | Secondary and descriptive contrasts |
| `e12_runtuh.csv` | Single-class collapse counts (0 of 20 models) |

## Timeline and what it can and cannot show

1. The specification (`prereg_e12.md`) was written by the authors on 21 December 2026, before the models were trained.
2. The notebook was run afterwards. Run date: [ISI: tanggal run Colab].
3. The files in this folder were uploaded to GitHub after the run. Git history therefore shows the upload date, not the date the specification was frozen. The specification is not registered with OSF or any independent registry; the manuscript says "specified by the authors, not independently registered".
4. Amendments are listed in `prereg_e12.md`, section 9, and are summarised here:
   - Amendment 1: the planned five paired seeds became three (42, 123, 2024) because the XLM-R E6M reference file holds only those seeds. The decision was made when the analysis stopped at the seed-completeness check, before any contrast was computed. Model result files already existed at that point; contrasts did not. Contrasts between EM and EI still use five seeds.
   - Amendment 2: the specification mentioned an OSF registration that was not carried out. The text above it is unchanged.

## Results (MOP macro-F1, differences paired on three seeds against T, 98.75% CI)

| Hypothesis | Contrast | Difference | CI | Decision |
|---|---|---|---|---|
| H-E12-1 | EM - T, n = 40 | -0.070 | [-0.118, -0.016] | not concluded |
| H-E12-2 | EI - T, n = 40 | -0.104 | [-0.174, -0.028] | T better |
| H-E12-3 | EM - T, n = 381 | -0.034 | [-0.079, +0.009] | not concluded |
| H-E12-4 | EI - T, n = 381 | -0.021 | [-0.067, +0.028] | not concluded |

The outcome is mixed under the specification's own interpretation rule, so each contrast is reported separately. Means over five seeds (EM, EI) and three seeds (XLM-R): at n = 40, EM 0.714, EI 0.660, XLM-R target-only 0.696, XLM-R transfer 0.773; at n = 381, EM 0.780, EI 0.790, XLM-R target-only 0.811, XLM-R transfer 0.811.

## Verification

MOP, argmax and AUC were recomputed independently from the stored logits for all 20 models and matched the CSV files. The XLM-R reference means matched `Hasil/e6m_xlmr_tabel_kondisi.csv`.

## Limitations

- Two BERT-base encoders, one corpus, one source-target pair (Indonesian to Malay), two training sizes.
- Three paired seeds for the contrasts against T.
- The documentation of the `mesolitica` model that we inspected does not state its pretraining corpus, so overlap with the test texts cannot be excluded.
- No prompted large language model was tested.

## Reproduction

Open the notebook in Colab with a GPU runtime, run the steps in order, and run the analysis step once after all 20 models finish. The notebook stops with a message if the XLM-R reference has fewer than three complete seeds.
