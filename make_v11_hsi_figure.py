#!/usr/bin/env python3
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; FIG=ROOT/'figures'; FIG.mkdir(exist_ok=True)
ip=ROOT/'results'/'hsi_v8'/'hsi_metric_summary.csv'; pv=ROOT/'results'/'pavia_v11'/'pavia_metric_summary.csv'
if not ip.exists() or not pv.exists(): raise SystemExit('Need Indian Pines and Pavia metric summaries before making v11 HSI figure')
D=[]
for scene,path in [('Indian Pines',ip),('Pavia University',pv)]:
    d=pd.read_csv(path); d=d[d.metric=='balanced_accuracy'].copy(); d['scene']=scene; D.append(d)
d=pd.concat(D,ignore_index=True)
# Indian Pines K-STTM was added after the legacy HSI summary was written;
# append its balanced-accuracy summary from the repeat-level file when needed.
kf=ROOT/'results'/'hsi_v8'/'ksttm_repeat.csv'
if kf.exists() and not ((d.scene=='Indian Pines') & d.method.astype(str).str.contains('K-STTM')).any():
    kr=pd.read_csv(kf)
    x=kr['balanced_accuracy'].to_numpy(float)
    d=pd.concat([d,pd.DataFrame([{'method':'K-STTM (samplewise)','metric':'balanced_accuracy','mean':x.mean(),'sd':x.std(ddof=1),'scene':'Indian Pines'}])],ignore_index=True)
# Normalize KSTTM naming from legacy Indian file if needed.
d['method']=d['method'].replace({'K-STTM':'K-STTM (samplewise)'})
methods=['Spectral RBF','Vector RBF','Tucker linear','WSEK','DuSK','K-STTM (samplewise)','CW Gaussian','CW Mexican Hat']
y=np.arange(len(methods)); fig,ax=plt.subplots(figsize=(8.6,5.2))
for offset,scene,mark in [(-.12,'Indian Pines','o'),(.12,'Pavia University','s')]:
    vals=[]; errs=[]
    for m in methods:
        q=d[(d.scene==scene)&(d.method==m)]
        vals.append(float(q.iloc[0]['mean'])); errs.append(float(q.iloc[0]['sd']))
    ax.errorbar(vals,y+offset,xerr=errs,fmt=mark,capsize=2,label=scene)
ax.set_yticks(y); ax.set_yticklabels(methods); ax.set_xlabel('Balanced accuracy'); ax.invert_yaxis(); ax.grid(axis='x',alpha=.25); ax.legend(); fig.tight_layout()
fig.savefig(FIG/'fig_v11_two_hsi_scenes.pdf',bbox_inches='tight')
fig.savefig(FIG/'fig_v11_two_hsi_scenes.png',dpi=300,bbox_inches='tight')
print(FIG/'fig_v11_two_hsi_scenes.pdf')
