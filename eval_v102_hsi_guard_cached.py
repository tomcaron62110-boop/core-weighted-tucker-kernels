#!/usr/bin/env python3
from pathlib import Path
import sys,time,json
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));import run_hsi_indian_pines_v8 as h
ROOT=HERE.parent;OUT=ROOT/'results'/'v10_2'
b=np.load(OUT/'hsi_guard_base_arrays.npz');X=b['X'];y=b['y'];coords=b['coords'];groups=b['groups'];kept=b['kept'].tolist()
z=np.load(OUT/'hsi_cw_mexhat_candidates.npz');cw={k:z[k] for k in z.files}
flat=h.normalize_rows(X.reshape(len(X),-1));vec={f'gamma={g}':h.rbf_gram(flat,g) for g in [0.1,0.5,2.0,8.0]}
rows=[];selections=[];splitrows=[];repeatrows=[]; failures=[]
for guard in [3,6,9]:
 print('GUARD',guard,flush=True)
 try:
  outer,aud=h.make_outer_splits(y,groups,coords,repeats=5,n_splits=4,guard_px=guard);splitrows.append(aud)
 except Exception as e:
  failures.append(dict(guard_px=guard,stage='outer',reason=str(e))); print('FAIL outer',e,flush=True); continue
 for method,cand in [('Vector RBF',vec),('CW Mexican Hat',cw)]:
  try:
   t=time.perf_counter();rd,sd,_=h.nested_multiclass(y,groups,coords,cand,outer,guard_px=guard,inner_folds=3);elapsed=time.perf_counter()-t
   rd.insert(0,'guard_px',guard);rd.insert(1,'method',method);sd.insert(0,'guard_px',guard);sd.insert(1,'method',method);repeatrows.append(rd);selections.append(sd)
   x=rd.balanced_accuracy.to_numpy(float);row=dict(guard_px=guard,method=method,status='feasible',balanced_accuracy_mean=float(x.mean()),balanced_accuracy_sd=float(x.std(ddof=1)),accuracy_mean=float(rd.accuracy.mean()),macro_f1_mean=float(rd.macro_f1.mean()),macro_auc_mean=float(rd.macro_auc_ovr.mean()),mean_train_after_purge=float(aud.train_after_purge.mean()),mean_train_before_purge=float(aud.train_before_purge.mean()),mean_test_n=float(aud.test_n.mean()),cv_seconds=elapsed,reason='');rows.append(row);print(row,flush=True)
  except Exception as e:
   row=dict(guard_px=guard,method=method,status='infeasible',balanced_accuracy_mean=np.nan,balanced_accuracy_sd=np.nan,accuracy_mean=np.nan,macro_f1_mean=np.nan,macro_auc_mean=np.nan,mean_train_after_purge=float(aud.train_after_purge.mean()),mean_train_before_purge=float(aud.train_before_purge.mean()),mean_test_n=float(aud.test_n.mean()),cv_seconds=np.nan,reason=str(e));rows.append(row);failures.append(dict(guard_px=guard,stage='inner/cv',method=method,reason=str(e)));print('FAIL',method,e,flush=True);break
pd.DataFrame(rows).to_csv(OUT/'hsi_guard_sensitivity_summary.csv',index=False)
if repeatrows: pd.concat(repeatrows,ignore_index=True).to_csv(OUT/'hsi_guard_sensitivity_repeat.csv',index=False)
if selections: pd.concat(selections,ignore_index=True).to_csv(OUT/'hsi_guard_sensitivity_selections.csv',index=False)
if splitrows: pd.concat(splitrows,ignore_index=True).to_csv(OUT/'hsi_guard_sensitivity_split_audit.csv',index=False)
pd.DataFrame(failures).to_csv(OUT/'hsi_guard_sensitivity_failures.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False));print('DONE',flush=True)
