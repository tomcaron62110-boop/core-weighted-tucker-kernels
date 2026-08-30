#!/usr/bin/env python3
"""Run one non-TT method on the formal Pavia University v11 protocol."""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(HERE))
import run_hsi_indian_pines_v8 as h
import run_hsi_method as m
import run_hsi_pavia_v11 as p

METHODS=m.METHODS

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--method',required=True,choices=METHODS)
    ap.add_argument('--root',type=Path,default=ROOT); a=ap.parse_args()
    out=a.root/'results'/'pavia_v11'; out.mkdir(parents=True,exist_ok=True)
    cube,gt,hashes,X,y,coords,groups,pur,kept,audit,outer,split_audit=p.prepare_dataset(a.root/'data',True)
    ranks=[(2,2,3),(3,3,5),(3,3,8)]
    decs=[h.hosvd(x,(3,3,8)) for x in X]
    t=time.perf_counter(); cand=m.build_one(a.method,X,decs,ranks); build_s=time.perf_counter()-t
    t=time.perf_counter(); rd,sd,cd=h.nested_multiclass(y,groups,coords,cand,outer,guard_px=6,inner_folds=3); cv_s=time.perf_counter()-t
    slug=a.method.lower().replace(' ','_').replace('-','_')
    rd.insert(0,'method',a.method); sd.insert(0,'method',a.method); cd.insert(0,'method',a.method)
    rd.to_csv(out/f'{slug}_repeat.csv',index=False); sd.to_csv(out/f'{slug}_selection.csv',index=False); cd.to_csv(out/f'{slug}_classrecall.csv',index=False)
    (out/f'{slug}_timing.json').write_text(json.dumps({'method':a.method,'candidate_count':len(cand),'build_seconds':build_s,'cv_seconds':cv_s},indent=2))
    print(a.method,'n',len(y),'classes',len(kept),'candidates',len(cand),'build_s',round(build_s,3),'cv_s',round(cv_s,3))
    print(rd.to_string(index=False))
if __name__=='__main__': main()
