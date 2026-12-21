# ---- E2: fungsi murni (numpy/sklearn), tidak bergantung pada PyTorch ----
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

D_MODEL, N_BASE = 768, 12
THETAS_E2 = [0.1, 0.3, 0.5, 0.8]     # ambang entropi ternormalisasi; 0.3 adalah titik utama (ditetapkan dari E1, bukan dari data E2)
PATIENCES_E2 = [3, 5]
THETA_MAIN = 0.3

def flops_layer(L):
    """FLOPs analitik satu layer encoder untuk L token: proyeksi (8 L d^2), skor/konteks atensi (4 L^2 d), FFN (16 L d^2)."""
    L = np.asarray(L, float)
    return 24 * L * D_MODEL**2 + 4 * L**2 * D_MODEL

def rel_flops(layers_used, ntok):
    f = flops_layer(ntok); lu = np.asarray(layers_used, float)
    return float((lu * f).sum() / (N_BASE * f).sum())

def softmax(LG):
    z = LG - LG.max(-1, keepdims=True); p = np.exp(z); return p / p.sum(-1, keepdims=True)

def norm_entropy(logits):
    p = softmax(logits)
    return -(p * np.log(p + 1e-12)).sum(-1) / np.log(logits.shape[-1])

def exit_entropy(U, theta):
    """U [K,n]. Layer keluar (1..K) = layer pertama dengan U<=theta; theta<0 = tidak pernah keluar dini."""
    K, n = U.shape
    if theta < 0: return np.full(n, K)
    ok = U <= theta
    return np.where(ok.any(0), ok.argmax(0) + 1, K)

def run_lengths(P):
    K, n = P.shape; r = np.ones((K, n), int)
    for l in range(1, K): r[l] = np.where(P[l] == P[l - 1], r[l - 1] + 1, 1)
    return r

def exit_patience(P, pat):
    K = P.shape[0]; ok = run_lengths(P) >= pat
    return np.where(ok.any(0), ok.argmax(0) + 1, K)

def metrics(y, pred):
    y = np.asarray(y); pred = np.asarray(pred)
    def prf(c):
        tp = ((y == c) & (pred == c)).sum(); fp = ((y != c) & (pred == c)).sum(); fn = ((y == c) & (pred != c)).sum()
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)
    pn, rn, fn_ = prf(0); pp, rp, fp_ = prf(1)
    return {'acc': float((y == pred).mean()), 'f1': float((fn_ + fp_) / 2), 'rneg': float(rn), 'pneg': float(pn), 'rpos': float(rp)}

def log_adj_from_prior(prior):
    """Koreksi prior (logit adjustment): kurangi log prior kelas dari tahap pelatihan TERAKHIR. Hanya memakai label latih, tidak memakai data uji."""
    return -np.log(np.clip(np.asarray(prior, float), 1e-6, 1.0))

def exit_table(LG, adj=None):
    """LG [K,n,2] logit per layer. Mengembalikan {nama_konfigurasi: (prediksi, layer_keluar)} (simulasi luring yang setara pemotongan nyata)."""
    if adj is not None: LG = LG + adj[None, None, :]
    K, n, _ = LG.shape; PL = LG.argmax(-1); U = norm_entropy(LG); ar = np.arange(n); out = {}
    for th in [-1.0] + THETAS_E2:
        lay = exit_entropy(U, th); out[f'ent_{th}'] = (PL[lay - 1, ar], lay)
    for pt in PATIENCES_E2:
        lay = exit_patience(PL, pt); out[f'pat_{pt}'] = (PL[lay - 1, ar], lay)
    return out, PL, U

def entry_from_logits(LGte, LGva, yte, yva, ntok, prior, n_target, n_source, train_s=0.0):
    """Satu entri hasil untuk satu model: semua titik operasi, mentah ('nama') dan dengan koreksi prior ('nama|pc')."""
    yte = np.asarray(yte); yva = np.asarray(yva); entry = {'n_target': int(n_target), 'n_source': int(n_source), 'train_s': round(float(train_s), 1),
                                                           'prior': [float(x) for x in prior], 'configs': {}, 'diag': {}}
    for tag, adj in (('', None), ('|pc', log_adj_from_prior(prior))):
        tab_te, PL, U = exit_table(LGte, adj); tab_va, _, _ = exit_table(LGva, adj)
        for cname, (pred, lay) in tab_te.items():
            m = metrics(yte, pred); m['layers'] = float(np.mean(lay)); m['rel_flops'] = rel_flops(lay, ntok)
            m['val_acc'] = float((np.asarray(tab_va[cname][0]) == yva).mean()); m['preds'] = [int(x) for x in pred]
            entry['configs'][cname + tag] = m
        if tag == '':
            entry['diag']['acc_per_layer'] = [float((PL[l] == yte).mean()) for l in range(PL.shape[0])]
            entry['diag']['U_mean_per_layer'] = [float(U[l].mean()) for l in range(U.shape[0])]
    P1 = softmax(LGte)[..., 1]
    entry['diag']['auc_per_layer'] = [float(roc_auc_score(yte, P1[l])) for l in range(P1.shape[0])]
    entry['diag']['auc_final'] = entry['diag']['auc_per_layer'][-1]
    return entry

def stratified_fraction(y, frac, seed):
    """Indeks subset berstrata sebesar `frac` dari data latih target (acak per seed)."""
    y = np.asarray(y); rng = np.random.default_rng(10_000 + seed); idx = []
    for c in np.unique(y):
        ic = np.where(y == c)[0]; k = max(2, int(round(frac * len(ic)))) if frac < 1 else len(ic)
        idx += rng.choice(ic, size=k, replace=False).tolist()
    return sorted(idx)


# ---- E2c: tambahan murni ----
def entry_e2c(LGte, LGva, yte, yva, ntok, prior, n_target, n_source, train_s=0.0):
    """entry_from_logits + (i) logit akhir uji dan validasi (untuk AUC dan titik operasi yang disamakan) dan (ii) layer keluar per butir uji (untuk FLOPs per butir)."""
    e = entry_from_logits(LGte, LGva, yte, yva, ntok, prior, n_target, n_source, train_s)
    e['logit_te'] = np.round(np.asarray(LGte[-1], float), 4).tolist(); e['logit_va'] = np.round(np.asarray(LGva[-1], float), 4).tolist()
    tab, _, _ = exit_table(LGte); e['lay'] = {k: [int(x) for x in v[1]] for k, v in tab.items() if k.startswith('ent_')}
    return e

def mop_preds(logit, k_neg):
    """Titik operasi yang disamakan: tepat k_neg prediksi negatif (skor negatif = logit0 - logit1 terbesar). logit [n,2] -> prediksi [n]."""
    s = np.asarray(logit)[:, 0] - np.asarray(logit)[:, 1]; order = np.argsort(-s, kind='stable'); pred = np.ones(len(s), int); pred[order[:int(k_neg)]] = 0; return pred
