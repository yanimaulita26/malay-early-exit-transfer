# Cross-lingual transfer for Malay sentiment with early-exit encoders: code, pre-specifications and result files

Code and result files for the manuscript *Cross-Lingual Transfer for Malay Sentiment Classification with
Early-Exit Encoders: Class Priors and Tuned Baselines* (Y. Maulita). Notes are in English; some file names
and the pre-specification texts are in Indonesian.

## Contents
| Folder | What it holds |
|---|---|
| `Praregistrasi/` | Dated pre-specifications (Indonesian), written before each experiment was run. Do not edit. Experiment 4 (E9) has no pre-specification date. |
| `Eksprimen/` | One Colab notebook per experiment (training + evaluation): E2c = Exp 1, E6 = Exp 2, E7 = Exp 3, E9 = Exp 4, E10 = Exp 5, E6M = sensitivity analysis. The E12 notebook (Exp 6) is in `E12/`. |
| `Hasil/` | Summary CSV files behind the tables (see `Hasil/README.md`). |
| `E11/` | Confirmation run of XLM-R on ten new seeds (stored logits, summary and decision CSV files). |
| `E12/` | Experiment 6: target-language encoders (Malay and Indonesian BERT) against tuned XLM-R transfer. Pre-specification with amendments, notebook, result files. See `E12/README.md`. |
| `kode_analisis/` | Scripts that need no GPU: TW split, post hoc decision rules (Table IX), TW label audit. |

## Order of running
1. Read the pre-specification of the experiment (`Praregistrasi/`).
2. Run the experiment notebook on a GPU (we used a Tesla T4 on Google Colab). Each notebook writes a
   `results_<exp>.json` (stored logits per seed and condition) and the CSV files in `Hasil/`.
3. `python kode_analisis/tw_split.py <TW csv> e10_data` builds the Twitter split used by E10 (data steps below).
4. `python kode_analisis/posthoc_decision_rules.py <folder with results_*.json> Hasil` rebuilds Table IX
   (`oprule_ringkasan.csv`). The stored-logit JSON files of the earlier experiments are not in the repository and are available from the author on request. The E11 logits (`.npz`) and the E12 result files are included. The summary CSVs are.
5. `kode_analisis/audit_tw.py` computes the label-audit statistics. The per-text audit file is not redistributed (it derives from the Indonesian tweet corpus, which has no licence); it is available from the author on request.

## Seeds and settings
- Five training seeds: 42, 123, 2024, 7, 99. Target sizes n = 20, 40, 80, 160, 381 (fixed-recipe arms at 40 and 381).
- Backbones: `bert-base-multilingual-cased` (mBERT) and XLM-R base, with 12 exit heads; learning-rate grid 1e-5, 2e-5, 5e-5.
- Twitter split: stratified 70/10/20 with seed 42 (3,425 / 490 / 979 texts). Label audit sample: 200 texts, `random_state = 2026`.
- Bootstrap intervals, Holm correction and the early-exit criterion are defined in the manuscript and in the pre-specifications.

## Data (not redistributed)
- **Malay news corpus:** github.com/malaysia-ai/malaysian-dataset, file `sentiment/news-sentiment/sentiment-data-v2.csv`, commit `87c0562` (7 Jan 2026), accessed 14 Dec 2026. The experiments used a byte-identical copy from github.com/asrafulsyifaa/Malay-Dataset; MD5 `a27decd1284e5735ce6ec96155c46bcc`.
- **Indonesian tweets (TW):** Ferdiana et al., JNTETI 8(4), 2019; github.com/ridife/dataset-idsa, commit `ad6726e` (6 Mar 2019), accessed 14 Dec 2026; MD5 `b0b65e1cabc8cb24f58fceb24323d0fa`. The repository has no licence, so the texts are not included here.
- **NusaX** (Winata et al., 2023) and **ID-SMSA**: download from the original sources and respect their licences.

## Software versions
- Colab session (GPU Tesla T4), versions recorded on 16 Dec 2026: Python 3.13.18, torch 2.14.1+cu130, transformers 5.24.1,
  scikit-learn 1.6.1, scipy 1.16.3, numpy 2.4.6, pandas 2.2.3. Colab updates its libraries over time, so these may differ
  slightly from the versions present when the experiments were trained (Oct–Dec 2026); they were not logged at that time.
- The notebooks install `transformers scikit-learn scipy accelerate sentencepiece` without pinned versions.
- Analysis scripts in `kode_analisis/` were run and checked with Python 3.13, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1 (`kode_analisis/requirements.txt`).

## Notes and limits
- Table IX is exploratory and was designed after the results were known.
- The post hoc comparison used class-stratified labelled samples, so it does not show how a random sample of 20–40 texts would behave.
- The label audit reported in the paper uses one human rater (the first author). An auxiliary AI check was also run; it is not used for any reported statistic.

## Licence
Code: MIT (see `LICENSE`); change before publishing if another licence is preferred. Result files and text: CC BY 4.0 suggested.
