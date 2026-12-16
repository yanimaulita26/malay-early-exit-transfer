"""Post hoc (exploratory) test of decision rules on stored test-set logits -> Table IX.

Input : the result files written by the experiment notebooks, all in one folder:
        results_e2c.json, results_e6m_{mbert,xlmr}.json, results_e7_{mbert,xlmr}.json,
        results_e10_{mbert,xlmr}.json   (each holds 'logit_te' of the final head per seed and condition)
Run   : python posthoc_decision_rules.py results_dir out_dir
Output: out_dir/oprule_ringkasan.csv  (two blocks, column 'tabel'; macro-F1 means over seeds, targets and arms)
Rules : argmax; Saerens EM (prior estimated from unlabelled test posteriors); EM-matched threshold;
        sample-matched threshold (positive share of the labelled target training sample, n > 0 only);
        MOP (oracle: true test share). Arms A and T are averaged (A, B, T in the sample-matched block).
Designed AFTER the results were known; none of this was pre-specified.
"""
import sys, os, json
import numpy as np, pandas as pd

R = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else "."
os.makedirs(OUT, exist_ok=True)

def softmax2(L):
    z = L - L.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def f1_from_pred(p, y):                      # macro-F1 over the two classes; p boolean = predicted positive
    tp = (p & (y == 1)).sum(); fp = (p & (y == 0)).sum(); fn = ((~p) & (y == 1)).sum(); tn = ((~p) & (y == 0)).sum()
    return (2 * tp / max(2 * tp + fp + fn, 1) + 2 * tn / max(2 * tn + fn + fp, 1)) / 2

def match_pred(s, rate):                     # call the top round(rate*N) scores positive
    k = min(max(int(round(rate * len(s))), 0), len(s))
    idx = np.argsort(-s, kind="stable"); p = np.zeros(len(s), bool); p[idx[:k]] = True; return p

def saerens(P0, prior_tr, iters=100):        # Saerens et al. (2002) EM prior correction
    pi = np.array(prior_tr, float).copy(); pt = pi.copy()
    for _ in range(iters):
        A = P0 * (pi / pt); A /= A.sum(1, keepdims=True); new = A.mean(0)
        if np.abs(new - pi).max() < 1e-6: pi = new; break
        pi = new
    A = P0 * (pi / pt); A /= A.sum(1, keepdims=True); return pi, A

def entries(path, mode):
    """yield (seed, arm, part, n, y, logits, prior) for every stored condition"""
    d = json.load(open(path)); ym = d["_meta"]["y"]
    for sd in [k for k in d if k.isdigit()]:
        for key, b in d[sd].items():
            if "logit_te" not in b: continue
            p = key.split("|")
            if mode == "e2c": arm, part, n = p; y = np.array(ym); n = float(n)
            else:
                arm, part, n = p; tgt = part.split(">")[-1]
                if tgt not in ym: continue
                y = np.array(ym[tgt]); n = int(n)
            yield sd, arm, part, n, y, np.array(b["logit_te"], float), b["prior"]

def block_em(path, tag, mode):               # argmax / Saerens / EM-matched / MOP
    rows = []
    for sd, arm, part, n, y, L, prior in entries(path, mode):
        s = L[:, 1] - L[:, 0]; pi, A = saerens(softmax2(L), prior); true = y.mean()
        rows.append(dict(exp=tag, arm=arm, n=n, f_arg=f1_from_pred(s > 0, y), f_saer=f1_from_pred(A[:, 1] > 0.5, y),
                         f_emmatch=f1_from_pred(match_pred(s, pi[1]), y), f_mop=f1_from_pred(match_pred(s, true), y),
                         est_err=abs(pi[1] - true)))
    return pd.DataFrame(rows)

def block_sample(path, tag, mode):           # sample-matched threshold; zero-shot has no target sample
    rows = []
    for sd, arm, part, n, y, L, prior in entries(path, mode):
        if n == 0: continue
        s = L[:, 1] - L[:, 0]; true = y.mean()
        rows.append(dict(exp=tag, arm=arm, part=part, n=n, f_arg=f1_from_pred(s > 0, y),
                         f_trmatch=f1_from_pred(match_pred(s, prior[1]), y), f_mop=f1_from_pred(match_pred(s, true), y),
                         prior_err=abs(prior[1] - true)))
    return pd.DataFrame(rows)

grp = lambda n: np.where(n == 0, "zero-shot", np.where(n <= 40, "n<=40", "n>=80"))
J = lambda name: os.path.join(R, name)
cols1 = ["f_arg", "f_saer", "f_emmatch", "f_mop", "est_err"]
parts1 = []
for bk in ["mbert", "xlmr"]:
    for tag, f, mode in [(f"E10_{bk}", f"results_e10_{bk}.json", "x"), (f"E7_{bk}", f"results_e7_{bk}.json", "x")]:
        D = block_em(J(f), tag, mode); D = D[D.arm.isin(["A", "T"])].assign(grp=lambda x: grp(x.n))
        parts1.append(D)
for bk in ["mbert", "xlmr"]:
    D = block_em(J(f"results_e6m_{bk}.json"), f"E6M_{bk}", "x"); D = D[D.arm.isin(["A", "T"])].assign(grp=lambda x: grp(x.n))
    parts1.append(D)
D1 = pd.concat(parts1)
# original file order: E10_mbert, E7_mbert, E10_xlmr, E7_xlmr (n>0 and zero-shot), then E6M
A1 = D1.groupby(["exp", "grp"])[cols1].mean().round(3).reset_index()

parts2 = [block_sample(J("results_e2c.json"), "E2c", "e2c")]
for bk in ["mbert", "xlmr"]:
    parts2.append(block_sample(J(f"results_e6m_{bk}.json"), f"E6M_{bk}", "x"))
for bk in ["mbert", "xlmr"]:
    parts2.append(block_sample(J(f"results_e7_{bk}.json"), f"E7_{bk}", "x"))
for bk in ["mbert", "xlmr"]:
    parts2.append(block_sample(J(f"results_e10_{bk}.json"), f"E10_{bk}", "x"))
Z = pd.concat(parts2); Z = Z[Z.arm.isin(["A", "B", "T"])]
Z["grp"] = np.where(Z.n <= 0.1, "small", np.where(Z.n <= 40, "n<=40", "n>=80"))
Z.loc[Z.exp == "E2c", "grp"] = np.where(Z.loc[Z.exp == "E2c", "n"] <= 0.1, "small(5-10%)", "full")
A2 = Z.groupby(["exp", "grp"])[["f_arg", "f_trmatch", "f_mop", "prior_err"]].mean().round(3).reset_index()
A1.insert(0, "tabel", "prevalensi terestimasi dari teks tak berlabel (EM)")
A2.insert(0, "tabel", "prevalensi dari sampel latih berlabel (tanpa zero-shot)")
out = pd.concat([A1, A2], ignore_index=True)
out.to_csv(os.path.join(OUT, "oprule_ringkasan.csv"), index=False)
print(out.to_string())
# Headline of Experiment 1 (5% Malay, uniform weights): gain B - A under the three rules
e = Z[(Z.exp == "E2c") & (Z.part == "U") & (Z.n == 0.05)].groupby("arm")[["f_arg", "f_trmatch", "f_mop"]].mean()
print("\nExp 1, 5% target, gain B-A:\n", (e.loc["B"] - e.loc["A"]).round(3))
