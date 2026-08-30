#!/usr/bin/env python3
from pathlib import Path
import sys, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run_eswa_v7 import SEED, stereo_depth, hosvd, exact_cw_gram, coupled_rff_features

OUT=HERE.parent/'results'/'v10_2'; OUT.mkdir(parents=True,exist_ok=True)
X,y,groups=stereo_depth(); rank=(3,3,2); a=1.0; kind='mexhat'
print('Stereo',X.shape,'groups',len(np.unique(groups)),flush=True)
t0=time.perf_counter(); decs=[hosvd(x,rank) for x in X]; hosvd_s=time.perf_counter()-t0
print('HOSVD',hosvd_s,flush=True)
t0=time.perf_counter(); K=exact_cw_gram(decs,rank,a,kind); exact_build_s=time.perf_counter()-t0
cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
folds=list(cv.split(np.zeros(len(y)),y,groups))
# exact fixed diagnostic
pp=np.full(len(y),-1); ss=np.full(len(y),np.nan)
t0=time.perf_counter()
for tr,te in folds:
    clf=SVC(kernel='precomputed',C=1.0,max_iter=20000,tol=1e-4)
    clf.fit(K[np.ix_(tr,tr)],y[tr]); pp[te]=clf.predict(K[np.ix_(te,tr)]); ss[te]=clf.decision_function(K[np.ix_(te,tr)])
exact_fit_s=time.perf_counter()-t0
rows=[dict(D='exact',balanced_accuracy=balanced_accuracy_score(y,pp),auc=roc_auc_score(y,ss),feature_seconds=exact_build_s,cv_fit_seconds=exact_fit_s,array_MB=K.nbytes/1e6,rel_kernel_error=0.0,sd_balanced_accuracy=0.0,sd_auc=0.0)]
for D in [128,256,512,1024,2048]:
    bas=[]; aucs=[]; errs=[]; fts=[]; fits=[]
    for s in range(5):
        t0=time.perf_counter(); F=coupled_rff_features(decs,rank,a,kind,D,SEED+22000+s); fts.append(time.perf_counter()-t0)
        errs.append(np.linalg.norm(F@F.T-K,'fro')/np.linalg.norm(K,'fro'))
        pred=np.full(len(y),-1); score=np.full(len(y),np.nan)
        t0=time.perf_counter()
        for tr,te in folds:
            clf=LinearSVC(C=1.0,dual='auto',max_iter=10000)
            clf.fit(F[tr],y[tr]); pred[te]=clf.predict(F[te]); score[te]=clf.decision_function(F[te])
        fits.append(time.perf_counter()-t0)
        bas.append(balanced_accuracy_score(y,pred)); aucs.append(roc_auc_score(y,score))
    rows.append(dict(D=D,balanced_accuracy=float(np.mean(bas)),auc=float(np.mean(aucs)),feature_seconds=float(np.mean(fts)),cv_fit_seconds=float(np.mean(fits)),array_MB=len(y)*D*8/1e6,rel_kernel_error=float(np.mean(errs)),sd_balanced_accuracy=float(np.std(bas,ddof=1)),sd_auc=float(np.std(aucs,ddof=1))))
    print('D',D,'BA',rows[-1]['balanced_accuracy'],'err',rows[-1]['rel_kernel_error'],flush=True)
df=pd.DataFrame(rows); df.insert(0,'dataset','Stereo near vs far RGB patches'); df.insert(1,'rank',str(rank)); df.insert(2,'a',a); df.to_csv(OUT/'stereo_crff_tradeoff.csv',index=False)
(Path(OUT/'stereo_crff_metadata.txt')).write_text(f'n={len(y)}\ngroups={len(np.unique(groups))}\nrank={rank}\na={a}\nkind={kind}\nhosvd_seconds={hosvd_s}\n',encoding='utf-8')
print(df.to_string(index=False))
