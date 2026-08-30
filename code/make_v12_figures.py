#!/usr/bin/env python3
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)

# Core-weight ablation: fixed diagnostic settings for HSI + 20-seed synthetic.
syn=pd.read_csv(ROOT/'results/v12/core_weight_ablation_synthetic.csv')
synm=syn.groupby(['scenario','weighting']).balanced_accuracy.agg(['mean','std']).reset_index()
hsi=pd.read_csv(ROOT/'results/v12/core_weight_ablation_hsi_fixed_summary.csv')
hsi=hsi[hsi.base_kernel=='mexhat'].copy()
weights=['Signed','Magnitude','Energy','Uniform']
conditions=['Core-shift\nsynthetic','Factor-shift\nsynthetic','Indian Pines\nfixed diagnostic','Pavia University\nfixed diagnostic']
vals=[]; errs=[]
for w in weights:
    s=synm[synm.weighting==w].set_index('scenario')
    hh=hsi[hsi.weighting==w].set_index('scene')
    vals.append([s.loc['core','mean'],s.loc['factor','mean'],hh.loc['Indian Pines','mean'],hh.loc['Pavia University','mean']])
    errs.append([s.loc['core','std'],s.loc['factor','std'],hh.loc['Indian Pines','std'],hh.loc['Pavia University','std']])
vals=np.array(vals); errs=np.array(errs)
x=np.arange(len(conditions)); width=0.19
fig,ax=plt.subplots(figsize=(9.0,4.8))
for i,w in enumerate(weights):
    ax.bar(x+(i-1.5)*width,vals[i],width,yerr=errs[i],capsize=2,label=w)
ax.set_ylabel('Balanced accuracy')
ax.set_xticks(x); ax.set_xticklabels(conditions)
ax.set_ylim(0.3,1.04)
ax.legend(ncol=4,fontsize=8,loc='upper center')
ax.grid(axis='y',alpha=.2)
fig.tight_layout()
fig.savefig(OUT/'fig_v12_core_weight_ablation.pdf',bbox_inches='tight')
fig.savefig(OUT/'fig_v12_core_weight_ablation.png',dpi=300,bbox_inches='tight')
plt.close(fig)

# Large-n runtime scaling.
med=pd.read_csv(ROOT/'results/v12/large_n_scaling_median.csv')
fig,ax=plt.subplots(figsize=(7.4,4.8))
ax.plot(med.n,med.exact_total_s,marker='o',label='Exact kernel pipeline')
ax.plot(med.n,med.crff_total_s,marker='s',label='CRFF-256 pipeline')
ax.set_xscale('log',base=2); ax.set_yscale('log')
ax.set_xlabel('Number of third-order tensor samples n')
ax.set_ylabel('Median end-to-end time (s)')
ax.set_xticks(med.n); ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax.grid(True,which='both',alpha=.2)
ax.legend()
fig.tight_layout()
fig.savefig(OUT/'fig_v12_large_n_scaling.pdf',bbox_inches='tight')
fig.savefig(OUT/'fig_v12_large_n_scaling.png',dpi=300,bbox_inches='tight')
plt.close(fig)
print('figures written')
