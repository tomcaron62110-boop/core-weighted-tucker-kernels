#!/usr/bin/env python3
"""Samplewise K-STTM baseline on the formal Pavia University v11 protocol."""
from pathlib import Path
import json,sys,time
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(HERE))
import run_hsi_indian_pines_v8 as h
import run_hsi_pavia_v11 as p
import run_ksttm_v10 as k

def main():
    out=ROOT/'results'/'pavia_v11'; out.mkdir(parents=True,exist_ok=True)
    cube,gt,hashes,X,y,coords,groups,pur,kept,audit,outer,split_audit=p.prepare_dataset(ROOT/'data',True)
    t=time.perf_counter(); cand=k.candidates_for(X); build=time.perf_counter()-t
    t=time.perf_counter(); rd,sd,cd=h.nested_multiclass(y,groups,coords,cand,outer,guard_px=6,inner_folds=3); cv=time.perf_counter()-t
    name='K-STTM (samplewise)'; rd.insert(0,'method',name); sd.insert(0,'method',name); cd.insert(0,'method',name)
    rd.to_csv(out/'ksttm_samplewise_repeat.csv',index=False); sd.to_csv(out/'ksttm_samplewise_selection.csv',index=False); cd.to_csv(out/'ksttm_samplewise_classrecall.csv',index=False)
    (out/'ksttm_samplewise_timing.json').write_text(json.dumps({'method':name,'candidate_count':len(cand),'build_seconds':build,'cv_seconds':cv},indent=2))
    print(rd.to_string(index=False))
if __name__=='__main__': main()
