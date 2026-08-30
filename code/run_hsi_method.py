#!/usr/bin/env python3
from pathlib import Path
import argparse, json, time, math, sys
import numpy as np, pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_hsi_indian_pines_v8 as h

METHODS=['Vector RBF','Spectral RBF','Tucker linear','WSEK','CW Gaussian','CW Mexican Hat','DuSK']

def build_one(method,X,decs,ranks):
    N=X[0].ndim
    if method=='Vector RBF':
        flat=h.normalize_rows(X.reshape(len(X),-1)); return {f'gamma={g}':h.rbf_gram(flat,g) for g in [0.1,0.5,2.0,8.0]}
    if method=='Spectral RBF':
        c0,c1=X.shape[1]//2,X.shape[2]//2; spec=h.normalize_rows(X[:,c0,c1,:]); return {f'gamma={g}':h.rbf_gram(spec,g) for g in [0.1,0.5,2.0,8.0]}
    if method=='Tucker linear':
        return {f'rank={r}':h.tucker_linear_gram(decs,r) for r in ranks}
    if method=='WSEK':
        fam={}; pgrid=sorted(set(h.P_EXTRA+[1.0/N]))
        for r in ranks:
            for p in pgrid:
                for g in h.G_GRID: fam[f'rank={r};p={p:.4g};g={g}']=h.wsek_gram(decs,r,g,p)
        return fam
    if method in ('CW Gaussian','CW Mexican Hat'):
        fam={}; kind='gaussian' if method=='CW Gaussian' else 'mexhat'
        for r in ranks:
            for a in h.A_GRID:
                # smaller HSI batch limits spectral-mode temporary memory
                fam[f'rank={r};a={a}']=h.exact_cw_gram(decs,r,a,kind,batch=4)
        return fam
    if method=='DuSK':
        fam={}
        for R in [2,3]:
            reps=[h.cp_decompose(x,R) for x in X]
            for g in h.G_GRID: fam[f'CP-rank={R};g={g}']=h.dusk_gram(reps,R,g)
        return fam
    raise ValueError(method)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--method',required=True,choices=METHODS); ap.add_argument('--root',type=Path,default=HERE.parent); a=ap.parse_args()
    out=a.root/'results'/'hsi_v8'; out.mkdir(parents=True,exist_ok=True)
    cube,gt,hashes=h.load_indian_pines(a.root/'data')
    X,lab,coords,groups,pur=h.extract_nonoverlap_patches(cube,gt,3,7/9,40,15)
    X,y,coords,groups,pur,kept,audit=h.filter_classes_and_cap(X,lab,coords,groups,pur,25,8,60)
    outer,split_audit=h.make_outer_splits(y,groups,coords,repeats=5,n_splits=4,guard_px=6)
    ranks=[(2,2,3),(3,3,5),(3,3,8)]
    decs=[h.hosvd(x,(3,3,8)) for x in X]
    t=time.perf_counter(); cand=build_one(a.method,X,decs,ranks); build_s=time.perf_counter()-t
    t=time.perf_counter(); rd,sd,cd=h.nested_multiclass(y,groups,coords,cand,outer,guard_px=6,inner_folds=3); cv_s=time.perf_counter()-t
    slug=a.method.lower().replace(' ','_').replace('-','_')
    rd.insert(0,'method',a.method); sd.insert(0,'method',a.method); cd.insert(0,'method',a.method)
    rd.to_csv(out/f'{slug}_repeat.csv',index=False); sd.to_csv(out/f'{slug}_selection.csv',index=False); cd.to_csv(out/f'{slug}_classrecall.csv',index=False)
    (out/f'{slug}_timing.json').write_text(json.dumps({'method':a.method,'candidate_count':len(cand),'build_seconds':build_s,'cv_seconds':cv_s},indent=2))
    print(a.method,'candidates',len(cand),'build_s',round(build_s,3),'cv_s',round(cv_s,3)); print(rd.to_string(index=False))
if __name__=='__main__': main()
