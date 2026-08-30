from pathlib import Path
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; RES=ROOT/'results'; FIG=ROOT/'figures'; FIG.mkdir(exist_ok=True)
# Real-data balanced accuracy, original three tasks, no fusion.
d=pd.read_csv(RES/'realdata_metric_summary.csv'); k=pd.read_csv(RES/'ksttm_v10_metric_summary.csv')
d=d[(d.metric=='balanced_accuracy') & (d.method!='Adaptive CW-WSEK fusion')]
k=k[k.metric=='balanced_accuracy'].copy(); k['method']='K-STTM (samplewise)'; d=pd.concat([d,k],ignore_index=True)
datasets=['Digits 3 vs 8 (all)','LFW face vs non-face','Stereo near vs far RGB patches']
methods=['Vector RBF','Tucker linear','WSEK','DuSK','K-STTM (samplewise)','CW Gaussian','CW Mexican Hat']
labels=['Digits 3/8','LFW','Stereo RGB']
x=np.arange(len(datasets)); width=.105
fig,ax=plt.subplots(figsize=(10.5,4.8))
for mi,m in enumerate(methods):
    vals=[]; errs=[]
    for ds in datasets:
        z=d[(d.dataset==ds)&(d.method==m)]
        vals.append(float(z.iloc[0]['mean'])); errs.append(float(z.iloc[0]['sd']))
    ax.bar(x+(mi-(len(methods)-1)/2)*width,vals,width,yerr=errs,capsize=2,label=m)
ax.set_xticks(x);ax.set_xticklabels(labels);ax.set_ylabel('Balanced accuracy');ax.set_ylim(.45,1.03);ax.legend(ncol=4,fontsize=8,loc='lower left');fig.tight_layout()
fig.savefig(FIG/'fig_v102_realdata_balacc.pdf',bbox_inches='tight');fig.savefig(FIG/'fig_v102_realdata_balacc.png',dpi=300,bbox_inches='tight');plt.close(fig)
# Synthetic two-method mechanism plot, fusion moved to supplement.
s=pd.read_csv(RES/'synthetic_20seed_robustness.csv'); s=s[s.method.isin(['WSEK','CW MexHat'])]
scens=['core','factor']; disp=['Core-shift','Factor-shift']; methods2=['WSEK','CW MexHat']; x=np.arange(2); width=.32
fig,ax=plt.subplots(figsize=(6.5,4.4))
for mi,m in enumerate(methods2):
    means=[]; ci=[]
    for sc in scens:
        v=s[(s.scenario==sc)&(s.method==m)].balanced_accuracy.to_numpy();means.append(v.mean());ci.append(1.96*v.std(ddof=1)/np.sqrt(len(v)))
    ax.bar(x+(mi-.5)*width,means,width,yerr=ci,capsize=3,label='CW Mexican Hat' if m=='CW MexHat' else m)
ax.set_xticks(x);ax.set_xticklabels(disp);ax.set_ylabel('Balanced accuracy across 20 generators');ax.set_ylim(.48,1.02);ax.legend();fig.tight_layout()
fig.savefig(FIG/'fig_v102_synthetic_robustness.pdf',bbox_inches='tight');fig.savefig(FIG/'fig_v102_synthetic_robustness.png',dpi=300,bbox_inches='tight');plt.close(fig)
