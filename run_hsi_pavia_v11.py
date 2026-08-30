#!/usr/bin/env python3
"""Spatially disjoint Pavia University HSI benchmark for ESWA-v11.

Predeclared protocol (before inspecting predictive results):
  * standard Pavia University scene: 610 x 340 x 103, 9 classes;
  * fixed non-overlapping 3x3 spatial patches;
  * 7/9 dominant-class purity threshold;
  * deterministic adjacent-band averaging to 40 channels;
  * 30x30-pixel spatial macro-block groups in inner/outer CV;
  * 6-pixel Chebyshev guard-band purge around validation/test centers;
  * deterministic spatial round-robin cap of 60 patches/class;
  * 5 repeats x 4 outer folds, 3 inner folds;
  * balanced accuracy as the primary metric.

Expected files in --data-dir:
  PaviaU.mat     key: paviaU
  PaviaU_gt.mat  key: paviaU_gt
"""
from __future__ import annotations

import argparse, hashlib, json, math, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_hsi_indian_pines_v8 as ip
from run_eswa_v7 import hosvd, cp_decompose

PAVIA_CLASS_NAMES = {
    1: "Asphalt",
    2: "Meadows",
    3: "Gravel",
    4: "Trees",
    5: "Painted metal sheets",
    6: "Bare Soil",
    7: "Bitumen",
    8: "Self-Blocking Bricks",
    9: "Shadows",
}

# SHA256 values from the public Hugging Face mirror (danaroth/pavia).
EXPECTED_SHA256 = {
    "PaviaU.mat": "28447fa87f7a5797845e9a189c0da85e23b1d06a4ba7361e5ff44efbf834d2fb",
    "PaviaU_gt.mat": "23f6a426928f9b32984adffe659e29f554f9fb6c93b5a107528d308d5087a829",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pavia(data_dir: Path, verify_hash: bool = True):
    xfile = data_dir / "PaviaU.mat"
    yfile = data_dir / "PaviaU_gt.mat"
    if not xfile.exists() or not yfile.exists():
        missing = [str(p) for p in (xfile, yfile) if not p.exists()]
        raise FileNotFoundError("Missing Pavia University files: " + ", ".join(missing))
    hashes = {xfile.name: sha256_file(xfile), yfile.name: sha256_file(yfile)}
    if verify_hash:
        for fp in (xfile, yfile):
            exp = EXPECTED_SHA256[fp.name]
            if hashes[fp.name] != exp:
                raise ValueError(
                    f"SHA256 mismatch for {fp.name}: got {hashes[fp.name]}, expected {exp}. "
                    "Refusing to run the formal v11 experiment on an unverified file."
                )
    xd, yd = loadmat(xfile), loadmat(yfile)
    if "paviaU" not in xd or "paviaU_gt" not in yd:
        raise KeyError(
            f"Unexpected MAT keys. data={sorted(k for k in xd if not k.startswith('__'))}; "
            f"gt={sorted(k for k in yd if not k.startswith('__'))}"
        )
    cube = np.asarray(xd["paviaU"], dtype=np.float64)
    gt = np.asarray(yd["paviaU_gt"], dtype=np.int32)
    if cube.shape != (610, 340, 103) or gt.shape != (610, 340):
        raise ValueError(f"Expected PaviaU shapes (610,340,103)/(610,340); got {cube.shape}/{gt.shape}")
    return cube, gt, hashes


def extract_nonoverlap_patches(cube, gt, patch_size=3, purity=7/9, spectral_bins=40, block_size=30):
    if patch_size % 2 == 0:
        raise ValueError("patch_size must be odd")
    h, w, _ = cube.shape
    X, labels, coords, groups, purity_vals = [], [], [], [], []
    for i in range(0, h - patch_size + 1, patch_size):
        for j in range(0, w - patch_size + 1, patch_size):
            lab = gt[i:i+patch_size, j:j+patch_size]
            nz = lab[lab > 0]
            if nz.size == 0:
                continue
            cnt = Counter(map(int, nz.ravel()))
            y, c = cnt.most_common(1)[0]
            frac = c / float(patch_size * patch_size)
            if frac + 1e-12 < purity:
                continue
            if len(cnt) > 1 and cnt.most_common(2)[1][1] == c:
                continue
            p = ip.spectral_bin(cube[i:i+patch_size, j:j+patch_size], spectral_bins)
            X.append(ip.norm_tensor(p))
            labels.append(y)
            ci, cj = i + patch_size//2, j + patch_size//2
            coords.append((ci, cj))
            groups.append((ci // block_size) * 10000 + (cj // block_size))
            purity_vals.append(frac)
    if not X:
        raise RuntimeError("No PaviaU patches survived extraction")
    return (np.stack(X), np.asarray(labels,int), np.asarray(coords,int),
            np.asarray(groups,int), np.asarray(purity_vals,float))


def spatial_round_robin(indices, groups, cap):
    by_group = defaultdict(list)
    for idx in sorted(map(int, indices)):
        by_group[int(groups[idx])].append(idx)
    keys = sorted(by_group); selected=[]; cursor=0
    while len(selected) < min(cap, len(indices)):
        progress=False
        for g in keys:
            if cursor < len(by_group[g]):
                selected.append(by_group[g][cursor]); progress=True
                if len(selected) >= min(cap, len(indices)): break
        if not progress: break
        cursor += 1
    return np.asarray(selected,int)


def filter_classes_and_cap(X, labels, coords, groups, purity_vals,
                           min_patches=25, min_groups=8, max_per_class=60):
    keep=[]; audit=[]
    for c in sorted(np.unique(labels)):
        ii=np.flatnonzero(labels==c); ng=len(np.unique(groups[ii]))
        ok=len(ii)>=min_patches and ng>=min_groups
        audit.append(dict(original_label=int(c), class_name=PAVIA_CLASS_NAMES.get(int(c),str(c)),
                          candidate_patches=len(ii), spatial_groups=ng, eligible=ok))
        if ok: keep.append(int(c))
    if len(keep)<3:
        raise RuntimeError(f"Only {len(keep)} classes meet predeclared sufficiency rules")
    sel=[]
    for c in keep:
        sel.extend(spatial_round_robin(np.flatnonzero(labels==c),groups,max_per_class).tolist())
    sel=np.asarray(sorted(sel),int); cmap={c:k for k,c in enumerate(keep)}
    y=np.asarray([cmap[int(v)] for v in labels[sel]],int)
    return X[sel],y,coords[sel],groups[sel],purity_vals[sel],keep,pd.DataFrame(audit)


def prepare_dataset(data_dir: Path, verify_hash=True):
    cube,gt,hashes=load_pavia(data_dir,verify_hash=verify_hash)
    X,lab,coords,groups,pur=extract_nonoverlap_patches(cube,gt,3,7/9,40,30)
    X,y,coords,groups,pur,kept,audit=filter_classes_and_cap(X,lab,coords,groups,pur,25,8,60)
    outer,split_audit=ip.make_outer_splits(y,groups,coords,repeats=5,n_splits=4,guard_px=6)
    return cube,gt,hashes,X,y,coords,groups,pur,kept,audit,outer,split_audit


def preflight(data_dir: Path, out_dir: Path, verify_hash=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    cube,gt,hashes,X,y,coords,groups,pur,kept,audit,outer,split_audit=prepare_dataset(data_dir,verify_hash)
    audit.to_csv(out_dir/'pavia_class_eligibility_audit.csv',index=False)
    split_audit.to_csv(out_dir/'pavia_spatial_split_audit.csv',index=False)
    rows=[]
    for k,orig in enumerate(kept):
        ii=np.flatnonzero(y==k)
        rows.append(dict(class_index=k,original_label=orig,class_name=PAVIA_CLASS_NAMES[orig],
                         selected_patches=len(ii),selected_groups=len(np.unique(groups[ii])),
                         mean_patch_purity=float(pur[ii].mean())))
    pd.DataFrame(rows).to_csv(out_dir/'pavia_selected_class_summary.csv',index=False)
    class_counts=[]
    for rep,folds in enumerate(outer):
        for fold,(tr,te) in enumerate(folds):
            inner=ip.make_inner_splits(y,groups,coords,tr,ip.SEED+700000+rep*1000+fold,n_splits=3,guard_px=6)
            for k in range(len(kept)):
                class_counts.append(dict(repeat=rep,fold=fold,class_index=k,
                    train_count=int(np.sum(y[tr]==k)),test_count=int(np.sum(y[te]==k))))
    pd.DataFrame(class_counts).to_csv(out_dir/'pavia_outer_fold_class_counts.csv',index=False)
    meta=dict(dataset='Pavia University',raw_shape=list(map(int,cube.shape)),tensor_shape=list(map(int,X.shape[1:])),
              n_samples=int(len(y)),n_classes=int(len(kept)),retained_original_labels=list(map(int,kept)),
              retained_class_names=[PAVIA_CLASS_NAMES[c] for c in kept],patch_size=3,purity=7/9,
              spectral_bins=40,block_size=30,guard_px=6,max_per_class=60,outer_folds=4,inner_folds=3,
              repeats=5,data_sha256=hashes,seed=ip.SEED)
    (out_dir/'pavia_preflight_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return meta


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data-dir',type=Path,default=HERE.parent/'data');
    ap.add_argument('--out-dir',type=Path,default=HERE.parent/'results'/'pavia_v11');
    ap.add_argument('--skip-hash-check',action='store_true'); args=ap.parse_args()
    meta=preflight(args.data_dir,args.out_dir,verify_hash=not args.skip_hash_check)
    print(json.dumps(meta,indent=2))
    print('PAVIA PREFLIGHT PASS')

if __name__=='__main__': main()
