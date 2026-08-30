#!/usr/bin/env python3
"""Reproduce the v12 signed-core ablation.

The experiment is deliberately diagnostic rather than another tuned benchmark:
- synthetic: fixed rank (3,3,2), Mexican Hat a=1, C=1, 5-fold CV;
- HSI: fixed rank (3,3,5), a=1, C=1, Gaussian and Mexican Hat,
  using exactly the main spatial outer folds and 6-pixel guard purge.
"""
from pathlib import Path
import sys, math, json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(HERE))
import run_eswa_v7 as v7
import run_hsi_indian_pines_v8 as h
import run_hsi_pavia_v11 as p

SEED=v7.SEED
TRANSFORMS={
    'Signed': lambda G: G,
    'Magnitude': lambda G: np.abs(G),
    'Energy': lambda G: G*G,
    'Uniform': lambda G: np.ones_like(G),
}

def transform_decs(decs, mode):
    fn=TRANSFORMS[mode]
    return [(fn(G.copy()),[u.copy() for u in U],[s.copy() for s in S]) for G,U,S in decs]

def synth_ablation(nseeds=20):
    rows=[]; rank=(3,3,2)
    for si in range(nseeds):
        for scen in ['core','factor']:
            X,y=v7.synth(SEED+100+si,scen); dec=[v7.hosvd(x,rank) for x in X]
            cv=StratifiedKFold(5,shuffle=True,random_state=SEED+si)
            for weighting in TRANSFORMS:
                K=v7.exact_cw_gram(transform_decs(dec,weighting),rank,1.0,'mexhat')
                pred=np.full(len(y),-1)
                for tr,te in cv.split(np.zeros(len(y)),y):
                    clf=SVC(kernel='precomputed',C=1.0)
                    clf.fit(K[np.ix_(tr,tr)],y[tr]); pred[te]=clf.predict(K[np.ix_(te,tr)])
                rows.append(dict(seed_index=si,scenario=scen,weighting=weighting,base_kernel='mexhat',balanced_accuracy=balanced_accuracy_score(y,pred)))
        print('synthetic seed',si,flush=True)
    return pd.DataFrame(rows)

def prepare_scene(scene):
    if scene=='Indian Pines':
        cube,gt,_=h.load_indian_pines(ROOT/'data')
        X,lab,coords,groups,pur=h.extract_nonoverlap_patches(cube,gt,3,7/9,40,15)
        X,y,coords,groups,pur,kept,audit=h.filter_classes_and_cap(X,lab,coords,groups,pur,25,8,60)
        outer,_=h.make_outer_splits(y,groups,coords,repeats=5,n_splits=4,guard_px=6)
    elif scene=='Pavia University':
        _,_,_,X,y,coords,groups,pur,kept,audit,outer,_=p.prepare_dataset(ROOT/'data',True)
    else: raise ValueError(scene)
    return X,y,outer

def hsi_fixed_ablation(scene):
    X,y,outer=prepare_scene(scene); dec=[h.hosvd(x,(3,3,8)) for x in X]
    rows=[]
    for kind in ['gaussian','mexhat']:
        for weighting in TRANSFORMS:
            K=h.exact_cw_gram(transform_decs(dec,weighting),(3,3,5),1.0,kind,batch=4)
            for rep,folds in enumerate(outer):
                pred=np.full(len(y),-1)
                for tr,te in folds:
                    tr=np.asarray(tr,int); te=np.asarray(te,int)
                    clf=SVC(kernel='precomputed',C=1.0)
                    clf.fit(K[np.ix_(tr,tr)],y[tr]); pred[te]=clf.predict(K[np.ix_(te,tr)])
                rows.append(dict(scene=scene,base_kernel=kind,weighting=weighting,repeat=rep,balanced_accuracy=balanced_accuracy_score(y,pred)))
            print(scene,kind,weighting,flush=True)
    return pd.DataFrame(rows)

def paired_table(df,index_col,group_cols,ref='Signed'):
    rows=[]
    for keys,g in df.groupby(group_cols):
        if not isinstance(keys,tuple): keys=(keys,)
        piv=g.pivot(index=index_col,columns='weighting',values='balanced_accuracy'); rr=piv[ref]
        for w in [x for x in piv.columns if x!=ref]:
            d=(piv[w]-rr).dropna(); n=len(d); mean=float(d.mean()); sd=float(d.std(ddof=1))
            tcrit=2.093 if n==20 else (2.776 if n==5 else 1.96); half=tcrit*sd/math.sqrt(n)
            row={c:k for c,k in zip(group_cols,keys)}; row.update(weighting=w,mean_difference_vs_signed=mean,ci95_low=mean-half,ci95_high=mean+half); rows.append(row)
    return pd.DataFrame(rows)

def main():
    out=ROOT/'results'/'v12'; out.mkdir(parents=True,exist_ok=True)
    syn=synth_ablation(20); syn.to_csv(out/'core_weight_ablation_synthetic.csv',index=False)
    syn.groupby(['scenario','weighting']).balanced_accuracy.agg(['mean','std']).reset_index().to_csv(out/'core_weight_ablation_synthetic_summary.csv',index=False)
    paired_table(syn,'seed_index',['scenario']).to_csv(out/'core_weight_ablation_synthetic_paired_vs_signed.csv',index=False)
    hsi=pd.concat([hsi_fixed_ablation('Indian Pines'),hsi_fixed_ablation('Pavia University')],ignore_index=True)
    hsi.to_csv(out/'core_weight_ablation_hsi_fixed_repeat.csv',index=False)
    hsi.groupby(['scene','base_kernel','weighting']).balanced_accuracy.agg(['mean','std']).reset_index().to_csv(out/'core_weight_ablation_hsi_fixed_summary.csv',index=False)
    paired_table(hsi,'repeat',['scene','base_kernel']).to_csv(out/'core_weight_ablation_hsi_fixed_paired_vs_signed.csv',index=False)
    (out/'core_weight_ablation_protocol.json').write_text(json.dumps({
        'synthetic':{'n_generators':20,'rank':[3,3,2],'base_kernel':'mexhat','a':1.0,'C':1.0},
        'hsi':{'rank':[3,3,5],'base_kernels':['gaussian','mexhat'],'a':1.0,'C':1.0,'guard_px':6,'note':'same outer spatial folds as main scene protocols'}
    },indent=2))
if __name__=='__main__': main()
