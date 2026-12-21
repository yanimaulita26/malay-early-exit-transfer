# ---- E11: konfirmasi pra-terdaftar atas kegagalan early exit XLM-R. Jalankan SETELAH Langkah 1-9 notebook E10 (fungsi Dyn, tune, all_logits, DATA dst. harus sudah ada). ----
E11_BACKBONE = 'xlmr'
E11_CONDS = [('NX', 80), ('NX', 381), ('TW', 381)]       # lengan target-saja ditala (A), tiga kondisi
E11_SEEDS = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]     # seed BARU: konfirmatori (tidak ada di E10)
E11_REPRO = [2024, 99]                                   # seed E10 yang gagal: hanya cek reproduksi, tidak masuk analisis konfirmatori
E11_DIR = 'e11_out'
assert not set(E11_SEEDS) & set(SEEDS), 'seed konfirmatori harus berbeda dari seed E10'

def _free():
    gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None

def run_e11(seeds, conds=E11_CONDS, outdir=E11_DIR, backbone=E11_BACKBONE):
    """Resep IDENTIK dengan lengan A di run_e7 (subsample bersarang berstrata, set_seed(seed) sebelum Dyn(), tune dengan stage=2). Yang BARU hanya penyimpanan:
    logit SEMUA layer untuk uji dan validasi, label validasi, panjang token, LR/epoch terpilih. Blok yang sudah ada dilewati (aman diulang)."""
    os.makedirs(outdir, exist_ok=True); use_backbone(backbone); total = len(seeds) * len(conds); done = 0; t00 = time.time()
    for seed in seeds:
        for (t, n) in conds:
            fn = os.path.join(outdir, f'{backbone}_s{seed}_{t}_{n}.npz'); done += 1
            if os.path.exists(fn): continue
            trX, trY, vaX, vaY, teX, teY = DATA[t]
            idx = subsample_n(trY, n, seed, 20_000) if n < len(trX) else list(range(len(trX)))
            X = [trX[i] for i in idx]; Y = [trY[i] for i in idx]
            def mk(): set_seed(seed); return Dyn().to(DEVICE)
            t0 = time.time(); m, sel = tune(mk, X, Y, vaX, vaY, seed, 2); ts = time.time() - t0
            LGte = all_logits(m, teX); LGva = all_logits(m, vaX)
            ntok = np.array([len(x) for x in tok(teX, truncation=True, max_length=MAXLEN)['input_ids']])
            np.savez_compressed(fn, LGte=LGte.astype(np.float32), LGva=LGva.astype(np.float32), yte=np.array(teY), yva=np.array(vaY), ntok=ntok,
                                lr=sel['lr'], ep=sel['ep'], epochs_total=sel['epochs_total'], val_f1=sel['val_f1'], train_s=ts, n=len(Y), seed=seed)
            if BKDIR:
                import shutil; os.makedirs(os.path.join(BKDIR, outdir), exist_ok=True); shutil.copyfile(fn, os.path.join(BKDIR, outdir, os.path.basename(fn)))
            acc_full = float((LGte[-1].argmax(-1) == np.array(teY)).mean())
            print(f'[{done}/{total}] seed {seed} {t} n={n} | LR {sel["lr"]:.0e} ep {sel["ep"]}/{sel["epochs_total"]} | acc layer akhir {acc_full:.3f} | {ts:.0f} dtk | total {(time.time()-t00)/60:.1f} mnt', flush=True)
            del m; _free()
    print('E11 selesai untuk seed', seeds)

if BKDIR and os.path.isdir(os.path.join(BKDIR, E11_DIR)):      # pulihkan dari Drive bila sesi Colab terputus
    import shutil; os.makedirs(E11_DIR, exist_ok=True)
    for f in os.listdir(os.path.join(BKDIR, E11_DIR)):
        if not os.path.exists(os.path.join(E11_DIR, f)): shutil.copyfile(os.path.join(BKDIR, E11_DIR, f), os.path.join(E11_DIR, f))
