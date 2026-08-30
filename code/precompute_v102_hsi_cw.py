from pathlib import Path
import sys,time,numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));import run_hsi_indian_pines_v8 as h
ROOT=HERE.parent;OUT=ROOT/'results'/'v10_2';OUT.mkdir(parents=True,exist_ok=True)
cube,gt,_=h.load_indian_pines(ROOT/'data');X,lab,coords,groups,pur=h.extract_nonoverlap_patches(cube,gt,3,7/9,40,15);X,y,coords,groups,pur,kept,audit=h.filter_classes_and_cap(X,lab,coords,groups,pur,25,8,60)
decs=[h.hosvd(x,(3,3,8)) for x in X]; data={}
for r in [(2,2,3),(3,3,5),(3,3,8)]:
 for a in h.A_GRID:
  k=f'rank={r};a={a}';print(k,flush=True);data[k]=h.exact_cw_gram(decs,r,a,'mexhat',batch=4)
np.savez_compressed(OUT/'hsi_cw_mexhat_candidates.npz',**data)
np.savez_compressed(OUT/'hsi_guard_base_arrays.npz',X=X,y=y,coords=coords,groups=groups,pur=pur,kept=np.array(kept))
print('saved',flush=True)
