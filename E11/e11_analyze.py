# ---- E11: analisis (numpy). Butuh fungsi dari e2c_core.py (norm_entropy, exit_entropy, rel_flops). Aturan dan ambang ditetapkan di prereg_e11.md SEBELUM data. ----
import glob, csv
THETA_GRID = [0.1, 0.3, 0.5, 0.8]; THETA_MAIN_E11 = 0.8
GATE_DELTA = 0.05          # R1: layer boleh jadi tempat keluar bila akurasi VALIDASI-nya >= akurasi validasi layer akhir - 0,05
CAL_TOL_MIN = 0.01         # R2: toleransi turun akurasi validasi = max(0,01; 1/n_validasi)
FAIL_DROP = -0.03          # sel "gagal" bila akurasi uji turun lebih dari 3 poin terhadap layer akhir
SAVE_MIN = 0.25            # kriteria naskah: penghematan FLOPs rata-rata >= 25%
N_BOOT = 10_000

def wilson(k, n, z=1.96):
    if n == 0: return (float('nan'),) * 2
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return (c - h, c + h)

def boot_ci(x, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed); m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(N_BOOT)]); return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def _acc_layers(LG, y): return (LG.argmax(-1) == np.asarray(y)[None]).mean(1)           # [K]
def _pred_at(LG, lay): return LG.argmax(-1)[lay - 1, np.arange(LG.shape[1])]

def gate_mask(LGva, yva, delta=GATE_DELTA):
    a = _acc_layers(LGva, yva); ok = a >= a[-1] - delta; ok[-1] = True; return ok

def lay_rule(LG, theta, allowed=None):
    U = norm_entropy(LG)
    if allowed is not None: U = np.where(allowed[:, None], U, np.inf)
    return exit_entropy(U, theta)

def calibrate_theta(LGva, yva, allowed=None):
    """Terbesar theta di THETA_GRID yang akurasi validasinya >= akurasi layer akhir - max(0,01; 1/n_val); None bila tidak ada (tidak keluar dini). HANYA memakai validasi."""
    nva = LGva.shape[1]; full = float((LGva[-1].argmax(-1) == np.asarray(yva)).mean()); tol = max(CAL_TOL_MIN, 1.0 / nva); best = None
    for th in sorted(THETA_GRID):
        lay = lay_rule(LGva, th, allowed); acc = float((_pred_at(LGva, lay) == np.asarray(yva)).mean())
        if acc >= full - tol - 1e-12: best = th
    return best

def analyze_cell(LGte, LGva, yte, yva, ntok):
    yte = np.asarray(yte); yva = np.asarray(yva); K = LGte.shape[0]; full = float((LGte[-1].argmax(-1) == yte).mean()); out = {'acc_full': full}
    gm = gate_mask(LGva, yva); th2 = calibrate_theta(LGva, yva); th3 = calibrate_theta(LGva, yva, gm)
    rules = {'R0_0.8': lay_rule(LGte, 0.8), 'R0_0.3': lay_rule(LGte, 0.3), 'R1': lay_rule(LGte, 0.8, gm),
             'R2': lay_rule(LGte, th2) if th2 is not None else np.full(LGte.shape[1], K), 'R3': lay_rule(LGte, th3, gm) if th3 is not None else np.full(LGte.shape[1], K)}
    for k, lay in rules.items():
        acc = float((_pred_at(LGte, lay) == yte).mean()); out[f'{k}_dacc'] = acc - full; out[f'{k}_save'] = 1 - rel_flops(lay, ntok); out[f'{k}_layers'] = float(lay.mean())
    out['theta_R2'] = -1 if th2 is None else th2; out['theta_R3'] = -1 if th3 is None else th3; out['gate_layers_allowed'] = int(gm.sum())
    lay0 = rules['R0_0.8']; mode = int(np.bincount(lay0, minlength=K + 1).argmax()); va_acc = _acc_layers(LGva, yva); p0 = max(np.mean(yva == 0), np.mean(yva == 1)); nva = len(yva)
    bound = p0 + 1.96 * np.sqrt(p0 * (1 - p0) / nva)
    out.update({'R0_mode_layer': mode, 'R0_mode_val_acc': float(va_acc[mode - 1]), 'chance_bound': float(bound), 'R0_mode_chance': bool(va_acc[mode - 1] <= bound),
                'R0_frac_exit_early': float((lay0 < K).mean()), 'fail_R0': bool(out['R0_0.8_dacc'] < FAIL_DROP)})
    for k in ('R1', 'R2', 'R3'): out[f'fail_{k}'] = bool(out[f'{k}_dacc'] < FAIL_DROP)
    return out

def load_cells(outdir, backbone, seeds, conds):
    rows = []
    for s in seeds:
        for (t, n) in conds:
            fn = os.path.join(outdir, f'{backbone}_s{s}_{t}_{n}.npz')
            if not os.path.exists(fn): continue
            z = np.load(fn); r = analyze_cell(z['LGte'], z['LGva'], z['yte'], z['yva'], z['ntok'])
            r.update({'seed': s, 'target': t, 'n': n, 'lr': float(z['lr']), 'val_f1': float(z['val_f1'])}); rows.append(r)
    return rows

def summarize(rows, conds):
    S = []
    for (t, n) in conds:
        R = [r for r in rows if r['target'] == t and r['n'] == n]
        if not R: continue
        for rule in ('R0_0.3', 'R0_0.8', 'R1', 'R2', 'R3'):
            d = np.array([r[f'{rule}_dacc'] for r in R]); sv = np.array([r[f'{rule}_save'] for r in R]); lo, hi = boot_ci(d)
            nf = int((d < FAIL_DROP).sum()); S.append({'target': t, 'n': n, 'rule': rule, 'n_seeds': len(R), 'mean_dacc': float(d.mean()), 'ci_lo': lo, 'ci_hi': hi, 'mean_save': float(sv.mean()),
                                                      'n_fail': nf, 'safe': bool(lo >= FAIL_DROP), 'meets_criterion': bool(lo >= FAIL_DROP and sv.mean() >= SAVE_MIN)})
    return S

def _seed_fail(rows, key):
    """Seed gagal = sedikitnya satu dari kondisinya gagal. Sel pada seed yang sama TIDAK bebas (inisialisasi kepala sama), jadi satuan inferensi adalah seed."""
    by = {}
    for r in rows: by[r['seed']] = by.get(r['seed'], False) or r[key]
    return sum(by.values()), len(by)

def verdict(rows, conds):
    """Aturan keputusan pra-terdaftar (prereg_e11.md). Hanya sel konfirmatori. Satuan inferensi: seed."""
    L = []; N = len(rows); nf, ns_ = _seed_fail(rows, 'fail_R0'); lo, hi = wilson(nf, ns_)
    e1 = (nf >= 2) if ns_ >= 10 else None
    L.append(f'H-E1 (kegagalan terulang pada seed baru): {nf}/{ns_} seed punya sedikitnya satu kondisi gagal pada aturan awal (theta=0,8); Wilson 95% [{lo:.2f}, {hi:.2f}] -> ' + ('DIDUKUNG (>=2 dari 10 seed)' if e1 else 'TIDAK DIDUKUNG' if e1 is False else 'belum lengkap (<10 seed)'))
    f0 = [r for r in rows if r['fail_R0']]; ok = [r for r in rows if not r['fail_R0']]; a = sum(r['R0_mode_chance'] for r in f0); b = sum(r['R0_mode_chance'] for r in ok)
    if f0: e2 = (a / len(f0) >= 0.8) and (b / max(1, len(ok)) <= 0.2); L.append(f'H-E2 (mekanisme; sel, bergantung antar-kondisi satu seed): layer keluar terbanyak berakurasi-validasi tingkat acak pada {a}/{len(f0)} sel gagal dan {b}/{len(ok)} sel tidak gagal -> ' + ('DIDUKUNG' if e2 else 'TIDAK DIDUKUNG'))
    else: e2 = None; L.append('H-E2: tidak dapat diuji (tidak ada sel gagal)')
    f1, _ = _seed_fail(rows, 'fail_R1'); S = summarize(rows, conds); s1 = [s for s in S if s['rule'] == 'R1']
    safe = (f1 <= 1) and all(s['safe'] for s in s1); eff = all(s['mean_save'] >= SAVE_MIN for s in s1)
    L.append(f'H-E3 (R1 aman): {f1}/{ns_} seed gagal; batas bawah CI akurasi >= -3 poin pada {sum(s["safe"] for s in s1)}/{len(s1)} kondisi -> ' + ('AMAN' if safe else 'TIDAK AMAN'))
    L.append('H-E3 (R1 berguna): penghematan rata-rata ' + ', '.join(f'{s["target"]}{s["n"]}: {s["mean_save"]:.0%}' for s in s1) + ' -> ' + ('>=25% pada semua kondisi' if eff else '<25% pada sedikitnya satu kondisi'))
    if e1 is None: msg = 'Belum lengkap.'
    elif not e1: msg = 'KEGAGALAN TIDAK TEREPLIKASI pada seed baru: laporkan sebagai ketidakstabilan seed pada run E10 (tingkat dengan CI).'
    elif safe and eff: msg = 'DIPERBAIKI: kegagalan terulang, dan gerbang validasi (R1) aman dan menghemat >=25%. Naskah: XLM-R aman hanya dengan gerbang validasi.'
    elif safe: msg = 'AMAN TETAPI KURANG BERGUNA: R1 mencegah kegagalan tetapi penghematan <25% pada sedikitnya satu kondisi.'
    else: msg = 'TIDAK DIPERBAIKI: kegagalan terulang dan R1 tidak aman. Naskah: early exit XLM-R tidak aman pada resep ini; penjelasan chance-level tetap hipotesis.'
    L.append('KESIMPULAN: ' + msg); return L, S

def run_analysis_e11(outdir=E11_DIR, backbone=E11_BACKBONE, seeds=E11_SEEDS, conds=E11_CONDS, repro=E11_REPRO, orig_json=None):
    rows = load_cells(outdir, backbone, seeds, conds); L, S = verdict(rows, conds)
    print('\n'.join(L)); print(f'\nSel konfirmatori terbaca: {len(rows)} dari {len(seeds) * len(conds)}')
    for s in S: print(f"{s['target']}{s['n']:>4} {s['rule']:7s} dAcc {s['mean_dacc']*100:+6.2f} [{s['ci_lo']*100:+6.2f}, {s['ci_hi']*100:+6.2f}] hemat {s['mean_save']:.0%} gagal {s['n_fail']}/{s['n_seeds']} aman={s['safe']} kriteria={s['meets_criterion']}")
    allr = rows + [dict(r, repro=True) for r in load_cells(outdir, backbone, repro, conds)]
    with open('e11_sel.csv', 'w', newline='') as f:
        keys = sorted({k for r in allr for k in r}); w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(allr)
    with open('e11_ringkasan.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(S[0])); w.writeheader(); w.writerows(S)
    open('e11_keputusan.txt', 'w').write('\n'.join(L))
    lrs = {}
    for r in rows: lrs.setdefault(r['fail_R0'], []).append(r['lr'])
    print('\nLR terpilih (deskriptif), sel gagal vs tidak gagal:', {('gagal' if k else 'tidak'): {f'{x:.0e}': v.count(x) for x in sorted(set(v))} for k, v in lrs.items()})
    rp = load_cells(outdir, backbone, repro, conds)
    if rp:
        print('Cek reproduksi (seed E10; GPU tidak deterministik penuh):')
        for r in rp: print(f"  seed {r['seed']} {r['target']}{r['n']}: acc layer akhir {r['acc_full']:.3f}, dAcc aturan awal {r['R0_0.8_dacc']*100:+.1f} poin, R1 {r['R1_dacc']*100:+.1f} poin")
    return rows, S, L
