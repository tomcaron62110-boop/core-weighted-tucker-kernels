#!/usr/bin/env python3
"""Faithful samplewise TT-SVD K-STTM baseline for ESWA-v10.

Implements the K-STTM-Prod and K-STTM-Sum kernels of Chen et al.,
Pattern Recognition 122 (2022) 108337, using the paper's explicitly
mentioned samplewise TT-decomposition option with common prescribed ranks.
All decomposition sign choices are made deterministic. Prod/Sum, TT rank,
Gaussian scale, and SVM C are selected only inside the same nested CV
protocol used by the other baselines.
"""
from pathlib import Path
import sys, math, json, time
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(HERE))
import run_eswa_v7 as b
import run_hsi_indian_pines_v8 as h

SIGMA_GRID=[0.5,1.0,2.0]


def _fix_svd_signs(U,Vt):
    U=U.copy(); Vt=Vt.copy()
    for j in range(U.shape[1]):
        k=int(np.argmax(np.abs(U[:,j])))
        if U[k,j] < 0:
            U[:,j]*=-1
            Vt[j,:]*=-1
    return U,Vt


def tt_svd(X, ranks):
    """Deterministic samplewise TT-SVD.

    ranks is the list/tuple of d-1 internal ranks. Returns cores
    [r_{k-1}, I_k, r_k], with r_0=r_d=1.
    """
    X=np.asarray(X,float)
    d=X.ndim
    if len(ranks)!=d-1:
        raise ValueError((X.shape,ranks))
    cores=[]
    C=X.copy()
    rprev=1
    for k in range(d-1):
        C=C.reshape(rprev*X.shape[k], -1)
        U,s,Vt=np.linalg.svd(C,full_matrices=False)
        rr=min(int(ranks[k]),len(s))
        U,Vt=_fix_svd_signs(U[:,:rr],Vt[:rr,:])
        s=s[:rr]
        cores.append(U.reshape(rprev,X.shape[k],rr))
        C=s[:,None]*Vt
        rprev=rr
    cores.append(C.reshape(rprev,X.shape[-1],1))
    return cores


def _mode_kernel(cores, mode, sigma):
    """All sample-pair Gaussian fiber kernels for one TT mode.

    Returns n x n x px x py with p = r_prev*r_next (same for all samples).
    """
    A=np.stack([c[mode] for c in cores])  # n,rp,I,rn
    n,rp,I,rn=A.shape
    F=np.transpose(A,(0,1,3,2)).reshape(n,rp*rn,I)
    q=np.sum(F*F,axis=2)
    dot=np.einsum('npi,mqi->nmpq',F,F,optimize=True)
    d2=np.maximum(q[:,None,:,None]+q[None,:,None,:]-2*dot,0.0)
    return np.exp(-d2/(2.0*sigma*sigma)).reshape(n,n,rp,rn,rp,rn)


def ksttm_gram(cores, sigma, scheme='prod'):
    d=len(cores[0]); n=len(cores)
    Ms=[_mode_kernel(cores,k,sigma) for k in range(d)]
    if d==2:
        # M0: n,n,1,r,1,r ; M1: n,n,r,1,r,1
        A=Ms[0][:,:,0,:,0,:]  # n,n,r,r
        B=Ms[1][:,:,:,0,:,0]  # n,n,r,r
        if scheme=='prod': K=np.einsum('ijab,ijab->ij',A,B,optimize=True)
        elif scheme=='sum': K=np.sum(A+B,axis=(2,3))
        else: raise ValueError(scheme)
    elif d==3:
        # M0 -> a,b ; M1 -> a,c,b,d ; M2 -> c,d
        A=Ms[0][:,:,0,:,0,:]
        B=Ms[1]  # n,n,r1,r2,r1,r2
        C=Ms[2][:,:,:,0,:,0]
        if scheme=='prod':
            K=np.einsum('ijab,ijacbd,ijcd->ij',A,B,C,optimize=True)
        elif scheme=='sum':
            r1=A.shape[2]; r2=C.shape[2]
            K=(r2*r2)*np.sum(A,axis=(2,3)) + np.sum(B,axis=(2,3,4,5)) + (r1*r1)*np.sum(C,axis=(2,3))
        else: raise ValueError(scheme)
    else:
        # General fallback, intentionally unused in current experiments.
        raise ValueError('K-STTM baseline currently supports order-2/3 tensors')
    return b.normalize_gram(K)


def rank_grid(X):
    if X.ndim==2:
        return [(2,),(3,),(4,)]
    if X.ndim==3:
        return [(2,2),(3,3)]
    raise ValueError(X.ndim)


def candidates_for(X):
    fam={}
    for r in rank_grid(X[0]):
        t0=time.perf_counter()
        reps=[tt_svd(x,r) for x in X]
        print(' TT rank',r,'decomp',round(time.perf_counter()-t0,3),flush=True)
        for sig in SIGMA_GRID:
            for scheme in ('prod','sum'):
                key=f'rank={r};scheme={scheme};sigma={sig}'
                t=time.perf_counter(); fam[key]=ksttm_gram(reps,sig,scheme)
                print('  ',key,'gram',round(time.perf_counter()-t,3),flush=True)
    return fam


def summarize_binary(rd,name):
    rows=[]
    for m in ['accuracy','balanced_accuracy','auc','sensitivity','specificity','f1']:
        x=rd[m].to_numpy(float); rows.append(dict(dataset=name,method='K-STTM',metric=m,mean=x.mean(),sd=x.std(ddof=1),ci95_half=2.776*x.std(ddof=1)/math.sqrt(len(x))))
    return pd.DataFrame(rows)


def run_binary():
    datasets=[('Digits 3 vs 8 (all)',)+b.digits_binary(),('LFW face vs non-face',)+b.lfw_face(),('Stereo near vs far RGB patches',)+b.stereo_depth()]
    summaries=[]; repeats=[]; sels=[]
    for name,X,y,g in datasets:
        print('\nKSTTM DATA',name,X.shape,flush=True)
        cand=candidates_for(X)
        rd,sd=b.nested_binary(y,g,cand,repeats=5)
        rd.insert(0,'method','K-STTM'); rd.insert(0,'dataset',name)
        sd.insert(0,'method','K-STTM'); sd.insert(0,'dataset',name)
        summaries.append(summarize_binary(rd,name)); repeats.append(rd); sels.append(sd)
        print(rd[['repeat','balanced_accuracy','auc']].to_string(index=False),flush=True)
    pd.concat(summaries,ignore_index=True).to_csv(ROOT/'results'/'ksttm_v10_metric_summary.csv',index=False)
    pd.concat(repeats,ignore_index=True).to_csv(ROOT/'results'/'ksttm_v10_repeat_metrics.csv',index=False)
    pd.concat(sels,ignore_index=True).to_csv(ROOT/'results'/'ksttm_v10_selections.csv',index=False)


def run_hsi():
    cube,gt,hashes=h.load_indian_pines(ROOT/'data')
    X,lab,coords,groups,pur=h.extract_nonoverlap_patches(cube,gt,3,7/9,40,15)
    X,y,coords,groups,pur,kept,audit=h.filter_classes_and_cap(X,lab,coords,groups,pur,25,8,60)
    outer,split_audit=h.make_outer_splits(y,groups,coords,repeats=5,n_splits=4,guard_px=6)
    print('\nKSTTM HSI',X.shape,'classes',len(np.unique(y)),flush=True)
    cand=candidates_for(X)
    rd,sd,cd=h.nested_multiclass(y,groups,coords,cand,outer,guard_px=6,inner_folds=3)
    rd.insert(0,'method','K-STTM'); sd.insert(0,'method','K-STTM'); cd.insert(0,'method','K-STTM')
    rd.to_csv(ROOT/'results'/'hsi_v8'/'ksttm_repeat.csv',index=False)
    sd.to_csv(ROOT/'results'/'hsi_v8'/'ksttm_selection.csv',index=False)
    cd.to_csv(ROOT/'results'/'hsi_v8'/'ksttm_classrecall.csv',index=False)
    print(rd.to_string(index=False),flush=True)


if __name__=='__main__':
    run_binary(); run_hsi()
