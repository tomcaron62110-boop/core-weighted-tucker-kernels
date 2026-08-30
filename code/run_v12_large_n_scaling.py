#!/usr/bin/env python3
from pathlib import Path
import sys,time,json,math
import numpy as np
import pandas as pd
from sklearn.svm import SVC, LinearSVC
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(HERE))
import run_eswa_v7 as v7

SEED=v7.SEED

def run(sizes=(250,500,1000,2000), repeats=3, D=256, rank=(3,3,2)):
    maxn=max(sizes)
    # Fast deterministic third-order stress-test data. Generation time is excluded from
    # the benchmark; all measured pipelines receive the same 10x9x8 tensors.
    rng=np.random.default_rng(SEED+8800)
    y=np.arange(maxn)%2
    X=rng.normal(size=(maxn,10,9,8))
    signal=np.zeros((10,9,8)); signal[:3,:3,:2]=0.35
    X += y[:,None,None,None]*signal[None,:,:,:]
    X -= X.mean(axis=(1,2,3),keepdims=True)
    X /= np.linalg.norm(X.reshape(maxn,-1),axis=1)[:,None,None,None]
    rows=[]
    for n in sizes:
        XX=X[:n]; yy=y[:n]
        for rep in range(repeats):
            t0=time.perf_counter(); dec=[v7.hosvd(x,rank) for x in XX]; hosvd_s=time.perf_counter()-t0
            t0=time.perf_counter(); K=v7.exact_cw_gram(dec,rank,1.0,'mexhat',batch=24); gram_s=time.perf_counter()-t0
            t0=time.perf_counter(); SVC(kernel='precomputed',C=1.0).fit(K,yy); ksvc_s=time.perf_counter()-t0
            t0=time.perf_counter(); F=v7.coupled_rff_features(dec,rank,1.0,'mexhat',D,SEED+50000+rep); rff_s=time.perf_counter()-t0
            t0=time.perf_counter(); LinearSVC(C=1.0,dual='auto',max_iter=10000).fit(F,yy); lsvc_s=time.perf_counter()-t0
            rows.append(dict(n=n,rep=rep,hosvd_s=hosvd_s,exact_gram_s=gram_s,kernel_svc_s=ksvc_s,crff_s=rff_s,linear_svc_s=lsvc_s,
                             exact_total_s=hosvd_s+gram_s+ksvc_s,crff_total_s=hosvd_s+rff_s+lsvc_s,
                             speedup=(hosvd_s+gram_s+ksvc_s)/(hosvd_s+rff_s+lsvc_s),
                             exact_representation_MB=K.nbytes/1e6,crff_representation_MB=F.nbytes/1e6))
            print('n',n,'rep',rep,'exact',rows[-1]['exact_total_s'],'crff',rows[-1]['crff_total_s'],'speedup',rows[-1]['speedup'],flush=True)
            del K,F,dec
    df=pd.DataFrame(rows)
    med=df.groupby('n').median(numeric_only=True).reset_index()
    # log-log slopes for kernel/feature construction and total pipelines
    x=np.log(med.n.to_numpy(float))
    slopes={}
    for col in ['exact_gram_s','crff_s','exact_total_s','crff_total_s']:
        slopes[col]=float(np.polyfit(x,np.log(med[col].to_numpy(float)),1)[0])
    return df,med,slopes

if __name__=='__main__':
    out=ROOT/'results'/'v12'; out.mkdir(parents=True,exist_ok=True)
    df,med,slopes=run(); df.to_csv(out/'large_n_scaling_raw.csv',index=False); med.to_csv(out/'large_n_scaling_median.csv',index=False)
    (out/'large_n_scaling_slopes.json').write_text(json.dumps(slopes,indent=2))
    print(med.to_string(index=False)); print(slopes)
