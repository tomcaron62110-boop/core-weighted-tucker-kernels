#!/usr/bin/env python3
from pathlib import Path
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(HERE))
import run_eswa_v7 as v7
from run_v12_core_ablation import transform_decs
rng=np.random.default_rng(20260830)
X=rng.normal(size=(24,7,6,5)); X=np.stack([v7.norm_tensor(x) for x in X])
decs=[v7.hosvd(x,(3,3,2)) for x in X]
vals={}
K0=v7.exact_cw_gram(decs,(3,3,2),1.0,'mexhat')
for w in ['Signed','Magnitude','Energy','Uniform']:
    K=v7.exact_cw_gram(transform_decs(decs,w),(3,3,2),1.0,'mexhat')
    vals[w+'_min_eigenvalue']=float(np.linalg.eigvalsh(K).min())
    vals[w+'_symmetry_max_abs']=float(np.max(np.abs(K-K.T)))
vals['signed_identity_max_abs']=float(np.max(np.abs(K0-v7.exact_cw_gram(transform_decs(decs,'Signed'),(3,3,2),1.0,'mexhat'))))
out=ROOT/'results'/'v12'/'v12_regression_checks.json'; out.write_text(json.dumps(vals,indent=2)); print(json.dumps(vals,indent=2))
