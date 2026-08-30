#!/usr/bin/env python3
from pathlib import Path
import math,sys
import numpy as np,pandas as pd
from scipy.stats import t as student_t
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results'/'pavia_v11'
EXPECTED=['Spectral RBF','Vector RBF','Tucker linear','WSEK','DuSK','K-STTM (samplewise)','CW Gaussian','CW Mexican Hat']
FILES={
'Spectral RBF':'spectral_rbf_repeat.csv','Vector RBF':'vector_rbf_repeat.csv','Tucker linear':'tucker_linear_repeat.csv',
'WSEK':'wsek_repeat.csv','DuSK':'dusk_repeat.csv','CW Gaussian':'cw_gaussian_repeat.csv','CW Mexican Hat':'cw_mexican_hat_repeat.csv',
'K-STTM (samplewise)':'ksttm_samplewise_repeat.csv'}

def main():
    missing=[f for f in FILES.values() if not (OUT/f).exists()]
    if missing: raise SystemExit('Missing Pavia result files: '+', '.join(missing))
    frames=[]
    for method,f in FILES.items():
        d=pd.read_csv(OUT/f); d['method']=method; frames.append(d)
    rd=pd.concat(frames,ignore_index=True); rd.to_csv(OUT/'pavia_repeat_metrics.csv',index=False)
    rows=[]
    for method,g in rd.groupby('method'):
        for metric in ['accuracy','balanced_accuracy','macro_f1','macro_auc_ovr']:
            x=g[metric].to_numpy(float); sd=x.std(ddof=1); t=float(student_t.ppf(.975,len(x)-1))
            rows.append(dict(method=method,metric=metric,mean=x.mean(),sd=sd,ci95_half=t*sd/math.sqrt(len(x))))
    sm=pd.DataFrame(rows); sm.to_csv(OUT/'pavia_metric_summary.csv',index=False)
    piv=rd.pivot(index='repeat',columns='method',values='balanced_accuracy'); ref=piv['Vector RBF']; eff=[]
    t=float(student_t.ppf(.975,len(ref)-1))
    for method in piv.columns:
        if method=='Vector RBF': continue
        d=(piv[method]-ref).dropna(); sd=d.std(ddof=1); half=t*sd/math.sqrt(len(d))
        eff.append(dict(method=method,mean_difference_vs_vector_rbf=d.mean(),ci95_low=d.mean()-half,ci95_high=d.mean()+half))
    pd.DataFrame(eff).to_csv(OUT/'pavia_paired_repeat_effects_vs_vector_rbf.csv',index=False)
    print(sm[sm.metric=='balanced_accuracy'].sort_values('mean',ascending=False).to_string(index=False))
if __name__=='__main__': main()
