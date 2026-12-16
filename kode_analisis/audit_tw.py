"""Agreement statistics for the TW label audit (200 random tweets, random_state=2026).

Input : CSV with columns  aid, gold, me, me_forced, you
        gold = corpus label (P/N); me = the AI rater's blind label (P/N/?); me_forced = forced choice;
        you  = the human rater's blind label (P/N/?).  See Hasil/audit_TW/*_tanpa_teks.csv (texts removed).
Run   : python audit_tw.py Hasil/audit_TW/TW_audit_tiga_penilai_tanpa_teks.csv
Reports raw agreement and Cohen's kappa with 2,000-resample percentile bootstrap CIs (seed 0).
'?' items are excluded from agreement and counted separately.
"""
import sys
import numpy as np, pandas as pd

def kap(x, y):
    x, y = pd.Series(x).reset_index(drop=True), pd.Series(y).reset_index(drop=True)
    po = (x == y).mean()
    pe = sum((x == c).mean() * (y == c).mean() for c in "PN")
    return po, (po - pe) / (1 - pe)

def boot(a, b, B=2000, seed=0):
    r = np.random.default_rng(seed); A = []; K = []
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    for _ in range(B):
        i = r.integers(0, len(a), len(a))
        po, k = kap(a.iloc[i], b.iloc[i]); A.append(po); K.append(k)
    return np.percentile(A, [2.5, 97.5]).round(3), np.percentile(K, [2.5, 97.5]).round(3)

m = pd.read_csv(sys.argv[1])
print("n =", len(m), "| human '?':", (m.you == "?").sum(), "| AI '?':", (m.me == "?").sum())
d = m[m.you != "?"]
print("human vs corpus  (n=%d):" % len(d), [round(float(v), 3) for v in kap(d.you, d.gold)], boot(d.you, d.gold))
u = m[m.me != "?"]
print("AI vs corpus     (n=%d):" % len(u), [round(float(v), 3) for v in kap(u.me, u.gold)], boot(u.me, u.gold))
print("AI forced choice, all 200:", [round(float(v), 3) for v in kap(m.me_forced, m.gold)], boot(m.me_forced, m.gold))
e = m[(m.you != "?") & (m.me != "?")]
print("shared judged items (n=%d)" % len(e))
print("  human vs AI    :", [round(float(v), 3) for v in kap(e.you, e.me)])
print("  AI vs corpus   :", [round(float(v), 3) for v in kap(e.me, e.gold)])
print("  human vs corpus:", [round(float(v), 3) for v in kap(e.you, e.gold)])
print("corpus positive share among human '?':", round((m[m.you == "?"].gold == "P").mean(), 3))
print("corpus positive share among AI '?'   :", round((m[m.me == "?"].gold == "P").mean(), 3))
print("human/corpus disagreements:", int((d.you != d.gold).sum()), "of", len(d))
