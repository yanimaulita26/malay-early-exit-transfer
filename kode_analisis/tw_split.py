"""Build the binary Twitter (TW) train/valid/test split used in Experiment 5 (E10).

Input : Indonesian_Sentiment_Twitter_Dataset_Labeled.csv (tab-separated; Ferdiana et al., 2019;
        github.com/ridife/dataset-idsa, commit ad6726e). Not redistributed here (no licence).
Output: tw_indotrain_2class.csv, tw_indovalid_2class.csv, tw_indotest_2class.csv (columns id,text,label)
Run   : python tw_split.py Indonesian_Sentiment_Twitter_Dataset_Labeled.csv out_dir
Rules : drop neutral (sentimen == 0); drop EVERY copy of a repeated normalised text (also copies with
        conflicting labels); drop texts shorter than 3 characters; stratified 70/10/20 split, seed 42.
Expected: 10,806 raw -> 4,894 binary texts (2,531 neg, 2,363 pos) -> 3,425 / 490 / 979 (506 negative in test).
"""
import sys, os, re, hashlib
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

src, out = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "e10_data")
tw = pd.read_csv(src, sep="\t")
norm = lambda s: re.sub(r"\s+", " ", str(s).lower()).strip()
tw["n"] = tw["Tweet"].map(norm)
raw = len(tw)
b = tw[tw["sentimen"] != 0].copy()
b = b.drop_duplicates("n", keep=False)
b["label"] = np.where(b["sentimen"] == -1, "negative", "positive")
b["text"] = b["Tweet"].astype(str).str.strip()
b = b[b["text"].str.len() >= 3].reset_index(drop=True)
print("raw", raw, "| binary, deduplicated", len(b),
      "| neg", (b.label == "negative").sum(), "pos", (b.label == "positive").sum())

tr_va, te = train_test_split(b, test_size=0.20, stratify=b["label"], random_state=42)
tr, va = train_test_split(tr_va, test_size=0.125, stratify=tr_va["label"], random_state=42)  # 0.125 x 0.80 = 10%
os.makedirs(out, exist_ok=True)
for name, df in (("train", tr), ("valid", va), ("test", te)):
    d = df[["text", "label"]].reset_index(drop=True)
    d.insert(0, "id", range(len(d)))
    d.to_csv(os.path.join(out, f"tw_indo{name}_2class.csv"), index=False)
    print(name, len(d), "neg", (d.label == "negative").sum(), "pos", (d.label == "positive").sum())
print("md5 of source file:", hashlib.md5(open(src, "rb").read()).hexdigest())  # b0b65e1cabc8cb24f58fceb24323d0fa
