import numpy as np, os, json, math, time
exec(open('e2c_core.py').read())
E11_DIR='t_out'; E11_BACKBONE='xlmr'; E11_CONDS=[('NX',80),('NX',381),('TW',381)]; E11_SEEDS=list(range(11,21)); E11_REPRO=[2024,99]
exec(open('e11_analyze.py').read())
os.makedirs(E11_DIR,exist_ok=True); rng=np.random.default_rng(1); K=12
def synth(n,nva,collapse,seed):
    r=np.random.default_rng(seed); y=r.integers(0,2,n); yv=r.integers(0,2,nva)
    def mk(yy,N):
        s=(2*yy-1)[None,:]; sig=np.linspace(0.15,4.0,K)[:,None]            # kalibrasi baik: logit tumbuh dengan layer
        z=sig*(s*0.9+r.normal(0,0.5,(K,N))); LG=np.stack([-z/2,z/2],-1)
        if collapse:                                                       # layer 1-7: konstan, yakin sedang (p~0,74 -> U~0,83->0,8), akurasi acak
            c=np.array([-0.5,0.5]) if r.random()<2 else None
            LG[:7]=np.array([-0.6,0.6])[None,None,:]*np.ones((7,N,1))
        return LG
    return mk(y,n),mk(yv,nva),y,yv
for (t,nn) in E11_CONDS:
    for s in E11_SEEDS+E11_REPRO:
        col = (s%3==0) or s==99
        nva=76 if t=='NX' else 490; nte=304 if t=='NX' else 979
        A,B,y,yv=synth(nte,nva,col,s*7+nn)
        np.savez_compressed(f'{E11_DIR}/xlmr_s{s}_{t}_{nn}.npz',LGte=A.astype(np.float32),LGva=B.astype(np.float32),yte=y,yva=yv,ntok=np.full(nte,30),lr=2e-5,ep=3,epochs_total=10,val_f1=0.8,train_s=1.0,n=nn,seed=s)
rows,S,L=run_analysis_e11()
# sanity: gerbang validasi menutup sel yang runtuh; aturan awal gagal pada sel runtuh
col=[r for r in rows if r['seed']%3==0]; ok=[r for r in rows if r['seed']%3!=0]  # sama dengan definisi runtuh di synth
print('runtuh: gagal R0',sum(r['fail_R0'] for r in col),'/',len(col),' R1',sum(r['fail_R1'] for r in col),' | tidak runtuh: gagal R0',sum(r['fail_R0'] for r in ok),' R1',sum(r['fail_R1'] for r in ok))
print('mode chance runtuh',sum(r['R0_mode_chance'] for r in col),'/',len(col),' tidak',sum(r['R0_mode_chance'] for r in ok),'/',len(ok))
# properti: R1 tanpa layer dangkal terlarang == aturan awal bila semua layer diizinkan
LG=np.random.default_rng(3).normal(size=(12,50,2)); assert (lay_rule(LG,0.8,np.ones(12,bool))==lay_rule(LG,0.8)).all()
print('Wilson(3,30)=',np.round(wilson(3,30),3))
