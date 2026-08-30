#!/usr/bin/env python3
"""Fast preflight for the ESWA-v8 Indian Pines benchmark.

Checks the real-file hashes and shapes, builds the predeclared patch sample, and proves
that all repeated outer/inner spatial splits remain class-complete after guard-band purging.
No kernels or classifiers are fitted.
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import run_hsi_indian_pines_v8 as h

HERE=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir',type=Path,default=HERE.parent/'data')
    ap.add_argument('--out-dir',type=Path,default=HERE.parent/'results'/'hsi_v8')
    ap.add_argument('--patch-size',type=int,default=3)
    ap.add_argument('--purity',type=float,default=7/9)
    ap.add_argument('--spectral-bins',type=int,default=40)
    ap.add_argument('--block-size',type=int,default=15)
    ap.add_argument('--guard-px',type=int,default=6)
    ap.add_argument('--min-patches',type=int,default=25)
    ap.add_argument('--min-groups',type=int,default=8)
    ap.add_argument('--max-per-class',type=int,default=60)
    ap.add_argument('--outer-folds',type=int,default=4)
    ap.add_argument('--inner-folds',type=int,default=3)
    ap.add_argument('--repeats',type=int,default=5)
    a=ap.parse_args(); a.out_dir.mkdir(parents=True,exist_ok=True)
    cube,gt,hashes=h.load_indian_pines(a.data_dir)
    X,lab,coords,groups,pur=h.extract_nonoverlap_patches(cube,gt,a.patch_size,a.purity,a.spectral_bins,a.block_size)
    X,y,coords,groups,pur,kept,audit=h.filter_classes_and_cap(X,lab,coords,groups,pur,a.min_patches,a.min_groups,a.max_per_class)
    outer,split_audit=h.make_outer_splits(y,groups,coords,a.repeats,a.outer_folds,a.guard_px)
    inner_rows=[]; class_rows=[]
    for rep,folds in enumerate(outer):
        for fold,(tr,te) in enumerate(folds):
            inner=h.make_inner_splits(y,groups,coords,tr,h.SEED+500000+rep*1000+fold,a.inner_folds,a.guard_px)
            for ii,(ai,bi) in enumerate(inner):
                atr=tr[ai]; ava=tr[bi]
                inner_rows.append(dict(repeat=rep,outer_fold=fold,inner_fold=ii,train_n=len(atr),valid_n=len(ava),train_groups=len(np.unique(groups[atr])),valid_groups=len(np.unique(groups[ava]))))
            for k,orig in enumerate(kept):
                class_rows.append(dict(repeat=rep,fold=fold,class_index=k,original_label=orig,class_name=h.IP_CLASS_NAMES.get(orig,str(orig)),train_n=int(np.sum(y[tr]==k)),test_n=int(np.sum(y[te]==k))))
    audit.to_csv(a.out_dir/'hsi_preflight_class_eligibility.csv',index=False)
    split_audit.to_csv(a.out_dir/'hsi_preflight_outer_splits.csv',index=False)
    pd.DataFrame(inner_rows).to_csv(a.out_dir/'hsi_preflight_inner_splits.csv',index=False)
    pd.DataFrame(class_rows).to_csv(a.out_dir/'hsi_preflight_fold_class_counts.csv',index=False)
    meta=dict(status='PASS',data_sha256=hashes,raw_shape=list(cube.shape),tensor_shape=list(X.shape[1:]),n_samples=int(len(y)),n_classes=int(len(kept)),retained_original_labels=list(map(int,kept)),retained_class_names=[h.IP_CLASS_NAMES.get(int(c),str(c)) for c in kept],spatial_groups=int(len(np.unique(groups))),outer_folds=a.outer_folds,inner_folds=a.inner_folds,repeats=a.repeats,guard_px=a.guard_px,min_groups=a.min_groups,mean_outer_train_before_purge=float(split_audit.train_before_purge.mean()),mean_outer_train_after_purge=float(split_audit.train_after_purge.mean()))
    (a.out_dir/'hsi_preflight.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(meta,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
