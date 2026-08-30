#!/usr/bin/env python3
from pathlib import Path
import sys,time,json
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import run_hsi_indian_pines_v8 as h
ROOT=HERE.parent; OUT=ROOT/'results'/'v10_2'; OUT.mkdir(parents=True,exist_ok=True)

cube,gt,hashes=h.load_indian_pines(ROOT/'data')
X,lab,coords,groups,pur=h.extract_nonoverlap_patches(cube,gt,3,7/9,40,15)
X,y,coords,groups,pur,kept,audit=h.filter_classes_and_cap(X,lab,coords,groups,pur,25,8,60)
ranks=[(2,2,3),(3,3,5),(3,3,8)]; decs=[h.hosvd(x,(3,3,8)) for x in X]
flat=h.normalize_rows(X.reshape(len(X),-1))
vec={f'gamma={g}':h.rbf_gram(flat,g) for g in [0.1,0.5,2.0,8.0]}
print('building CW MexHat candidates',flush=True); t=time.perf_counter(); cw={}
for r in ranks:
    for a in h.A_GRID:
        cw[f'rank={r};a={a}']=h.exact_cw_gram(decs,r,a,'mexhat',batch=4)
print('CW build seconds',time.perf_counter()-t,flush=True)
rows=[]; selections=[]; splitrows=[]
for guard in [3,6,9]:
    print('guard',guard,flush=True)
    outer,aud=h.make_outer_splits(y,groups,coords,repeats=5,n_splits=4,guard_px=guard)
    splitrows.append(aud)
    for method,cand in [('Vector RBF',vec),('CW Mexican Hat',cw)]:
        t=time.perf_counter(); rd,sd,_=h.nested_multiclass(y,groups,coords,cand,outer,guard_px=guard,inner_folds=3)
        rd.insert(0,'guard_px',guard); rd.insert(1,'method',method); sd.insert(0,'guard_px',guard); sd.insert(1,'method',method)
        selections.append(sd)
        x=rd.balanced_accuracy.to_numpy(float); rows.append(dict(guard_px=guard,method=method,balanced_accuracy_mean=float(x.mean()),balanced_accuracy_sd=float(x.std(ddof=1)),accuracy_mean=float(rd.accuracy.mean()),macro_f1_mean=float(rd.macro_f1.mean()),macro_auc_mean=float(rd.macro_auc_ovr.mean()),mean_train_after_purge=float(aud.train_after_purge.mean()),mean_train_before_purge=float(aud.train_before_purge.mean()),mean_test_n=float(aud.test_n.mean()),cv_seconds=time.perf_counter()-t))
        print(method,rows[-1],flush=True)
pd.DataFrame(rows).to_csv(OUT/'hsi_guard_sensitivity_summary.csv',index=False)
pd.concat(selections,ignore_index=True).to_csv(OUT/'hsi_guard_sensitivity_selections.csv',index=False)
pd.concat(splitrows,ignore_index=True).to_csv(OUT/'hsi_guard_sensitivity_split_audit.csv',index=False)
(OUT/'hsi_guard_sensitivity_metadata.json').write_text(json.dumps({'n_samples':len(y),'classes':[h.IP_CLASS_NAMES[c] for c in kept],'tensor_shape':list(X.shape[1:]),'guards':[3,6,9],'outer_folds':4,'repeats':5,'inner_folds':3,'data_sha256':hashes},indent=2),encoding='utf-8')
print(pd.DataFrame(rows).to_string(index=False))
