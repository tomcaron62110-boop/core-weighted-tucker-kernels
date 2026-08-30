from pathlib import Path
import sys, json, math, time
import numpy as np, pandas as pd
from scipy.stats import t as student_t
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; OUT=ROOT/'results'/'hsi_v8'; sys.path.insert(0,str(HERE))
import run_hsi_indian_pines_v8 as h
methods=['Vector RBF','Spectral RBF','Tucker linear','WSEK','DuSK','CW Gaussian','CW Mexican Hat']
slugs={m:m.lower().replace(' ','_').replace('-','_') for m in methods}
reps=[]; sels=[]; cls=[]
for m in methods:
    s=slugs[m]
    reps.append(pd.read_csv(OUT/f'{s}_repeat.csv'))
    sels.append(pd.read_csv(OUT/f'{s}_selection.csv'))
    cls.append(pd.read_csv(OUT/f'{s}_classrecall.csv'))
R=pd.concat(reps,ignore_index=True); Sels=pd.concat(sels,ignore_index=True); Cls=pd.concat(cls,ignore_index=True)
R.to_csv(OUT/'hsi_repeat_metrics.csv',index=False); Sels.to_csv(OUT/'hsi_hyperparameter_selections.csv',index=False); Cls.to_csv(OUT/'hsi_classwise_recall.csv',index=False)
rows=[]
for m in methods:
    d=R[R.method==m]
    tc=float(student_t.ppf(.975,len(d)-1))
    for met in ['accuracy','balanced_accuracy','macro_f1','macro_auc_ovr']:
        x=d[met].to_numpy(float); sd=float(x.std(ddof=1)); rows.append(dict(method=m,metric=met,mean=float(x.mean()),sd=sd,ci95_half=float(tc*sd/math.sqrt(len(x)))))
pd.DataFrame(rows).to_csv(OUT/'hsi_metric_summary.csv',index=False)
P=R.pivot(index='repeat',columns='method',values='balanced_accuracy'); ref=P['Vector RBF']; tc=float(student_t.ppf(.975,len(ref)-1)); eff=[]
for m in methods:
    if m=='Vector RBF': continue
    d=(P[m]-ref).dropna(); sd=float(d.std(ddof=1)); half=tc*sd/math.sqrt(len(d)); eff.append(dict(method=m,mean_difference_vs_vector_rbf=float(d.mean()),ci95_low=float(d.mean()-half),ci95_high=float(d.mean()+half)))
pd.DataFrame(eff).to_csv(OUT/'hsi_paired_repeat_effects_vs_vector_rbf.csv',index=False)
# recreate selected class summary exactly from verified real data
cube,gt,hashes=h.load_indian_pines(ROOT/'data')
X,lab,coords,groups,pur=h.extract_nonoverlap_patches(cube,gt,3,7/9,40,15)
X,y,coords,groups,pur,kept,audit=h.filter_classes_and_cap(X,lab,coords,groups,pur,25,8,60)
class_rows=[]
for k,orig in enumerate(kept):
    ii=np.flatnonzero(y==k); class_rows.append(dict(class_index=k,original_label=orig,class_name=h.IP_CLASS_NAMES.get(orig,str(orig)),selected_patches=len(ii),selected_groups=len(np.unique(groups[ii])),mean_patch_purity=float(pur[ii].mean())))
pd.DataFrame(class_rows).to_csv(OUT/'hsi_selected_class_summary.csv',index=False)
# use preflight outer split audit as formal spatial audit
pf=pd.read_csv(OUT/'hsi_preflight_outer_splits.csv'); pf.to_csv(OUT/'hsi_spatial_split_audit.csv',index=False)
pf_counts=pd.read_csv(OUT/'hsi_preflight_fold_class_counts.csv'); pf_counts.rename(columns={'outer_fold':'fold'}).to_csv(OUT/'hsi_outer_fold_class_counts.csv',index=False)
# timing metadata
build=cv=0.0; timing={}
for m in methods:
    q=json.loads((OUT/f'{slugs[m]}_timing.json').read_text()); timing[m]=q; build+=q['build_seconds']; cv+=q['cv_seconds']
meta=json.loads((OUT/'hsi_preflight.json').read_text())
meta.update(dict(dataset='Indian Pines corrected',source_bands=200,patch_size=3,patch_purity_threshold=7/9,spectral_bins=40,spectral_binning='deterministic adjacent-band mean; no cross-sample fitting',spatial_block_size=15,max_per_class=60,primary_metric='balanced_accuracy',ranks=[[2,2,3],[3,3,5],[3,3,8]],cp_ranks=[2,3],method_timings=timing,kernel_and_cv_seconds_total=build+cv,seed=h.SEED))
(OUT/'hsi_run_metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False))
print(pd.read_csv(OUT/'hsi_metric_summary.csv').query("metric=='balanced_accuracy'").sort_values('mean',ascending=False).to_string(index=False))
