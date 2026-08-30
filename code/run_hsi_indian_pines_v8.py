#!/usr/bin/env python3
"""Spatially disjoint Indian Pines HSI benchmark for ESWA-v8.

This script is intentionally conservative about spatial leakage:
  * fixed non-overlapping spatial patches (default 3x3),
  * deterministic spectral binning (default 200 -> 40 channels),
  * spatial macro-block groups in every inner/outer split,
  * a guard-band purge around held-out patch centers,
  * nested model selection using balanced accuracy only on training groups.

Expected files in --data-dir:
  Indian_pines_corrected.mat  key: indian_pines_corrected
  Indian_pines_gt.mat         key: indian_pines_gt

Outputs are written to results/hsi_v8 by default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import t as student_t
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import label_binarize
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_eswa_v7 import (  # noqa: E402
    SEED,
    A_GRID,
    C_GRID,
    G_GRID,
    P_EXTRA,
    cp_decompose,
    dusk_gram,
    exact_cw_gram,
    hosvd,
    normalize_rows,
    norm_tensor,
    rbf_gram,
    tucker_linear_gram,
    wsek_gram,
)

IP_CLASS_NAMES = {
    1: "Alfalfa",
    2: "Corn-notill",
    3: "Corn-mintill",
    4: "Corn",
    5: "Grass-pasture",
    6: "Grass-trees",
    7: "Grass-pasture-mowed",
    8: "Hay-windrowed",
    9: "Oats",
    10: "Soybean-notill",
    11: "Soybean-mintill",
    12: "Soybean-clean",
    13: "Wheat",
    14: "Woods",
    15: "Buildings-Grass-Trees-Drives",
    16: "Stone-Steel-Towers",
}

EXPECTED_SHA256 = {
    "Indian_pines_corrected.mat": "ec2f8808710919d566f70f0d4aa885aae1ddfd42b734aba71c5e12ca65450939",
    "Indian_pines_gt.mat": "65c4687a8ab04f6da4789799bc3bc4f6e88bccac3ed6a2e6ae367e5e6b9e429c",
}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_indian_pines(data_dir: Path):
    xfile = data_dir / "Indian_pines_corrected.mat"
    yfile = data_dir / "Indian_pines_gt.mat"
    if not xfile.exists() or not yfile.exists():
        missing = [str(p) for p in (xfile, yfile) if not p.exists()]
        raise FileNotFoundError(
            "Missing Indian Pines files: " + ", ".join(missing)
            + ". Run code/fetch_indian_pines.py or place the two .mat files in data/."
        )
    hashes = {xfile.name: sha256_file(xfile), yfile.name: sha256_file(yfile)}
    for fp in (xfile, yfile):
        exp = EXPECTED_SHA256.get(fp.name)
        if exp and hashes[fp.name] != exp:
            raise ValueError(
                f"SHA256 mismatch for {fp.name}: got {hashes[fp.name]}, expected {exp}. "
                "Refusing to run on an unverified or synthetic file."
            )
    xd = loadmat(xfile)
    yd = loadmat(yfile)
    if "indian_pines_corrected" not in xd or "indian_pines_gt" not in yd:
        raise KeyError(
            "Unexpected MAT keys. Expected indian_pines_corrected and indian_pines_gt. "
            f"Found data keys={sorted(k for k in xd if not k.startswith('__'))}, "
            f"gt keys={sorted(k for k in yd if not k.startswith('__'))}."
        )
    cube = np.asarray(xd["indian_pines_corrected"], dtype=np.float64)
    gt = np.asarray(yd["indian_pines_gt"], dtype=np.int32)
    if cube.ndim != 3 or gt.shape != cube.shape[:2]:
        raise ValueError(f"Unexpected shapes: cube={cube.shape}, gt={gt.shape}")
    if cube.shape != (145, 145, 200) or gt.shape != (145, 145):
        raise ValueError(f"Expected standard corrected Indian Pines shapes (145,145,200)/(145,145); got {cube.shape}/{gt.shape}")
    return cube, gt, hashes


def spectral_bin(patch: np.ndarray, bins: int) -> np.ndarray:
    """Deterministic adjacent-band mean; no population statistic is estimated."""
    b = patch.shape[-1]
    if bins <= 0 or bins >= b:
        return patch
    edges = np.linspace(0, b, bins + 1, dtype=int)
    out = np.empty(patch.shape[:-1] + (bins,), dtype=np.float64)
    for j in range(bins):
        lo, hi = int(edges[j]), int(edges[j + 1])
        if hi <= lo:
            hi = min(lo + 1, b)
        out[..., j] = patch[..., lo:hi].mean(axis=-1)
    return out


def extract_nonoverlap_patches(
    cube: np.ndarray,
    gt: np.ndarray,
    patch_size: int = 3,
    purity: float = 7 / 9,
    spectral_bins: int = 40,
    block_size: int = 15,
):
    """Extract non-overlapping HSI patches, labeled by a dominant nonzero class."""
    if patch_size % 2 == 0:
        raise ValueError("patch_size should be odd for an unambiguous center")
    h, w, _ = cube.shape
    X, labels, coords, groups, purity_vals = [], [], [], [], []
    for i in range(0, h - patch_size + 1, patch_size):
        for j in range(0, w - patch_size + 1, patch_size):
            lab = gt[i : i + patch_size, j : j + patch_size]
            nz = lab[lab > 0]
            if nz.size == 0:
                continue
            cnt = Counter(map(int, nz.ravel()))
            y, c = cnt.most_common(1)[0]
            frac = c / float(patch_size * patch_size)
            if frac + 1e-12 < purity:
                continue
            # Avoid an ambiguous label if two nonzero classes tie.
            if len(cnt) > 1 and cnt.most_common(2)[1][1] == c:
                continue
            p = cube[i : i + patch_size, j : j + patch_size]
            p = spectral_bin(p, spectral_bins)
            X.append(norm_tensor(p))
            labels.append(y)
            ci = i + patch_size // 2
            cj = j + patch_size // 2
            coords.append((ci, cj))
            groups.append((ci // block_size) * 1000 + (cj // block_size))
            purity_vals.append(frac)
    if not X:
        raise RuntimeError("No patches survived the extraction rule.")
    return (
        np.stack(X),
        np.asarray(labels, dtype=int),
        np.asarray(coords, dtype=int),
        np.asarray(groups, dtype=int),
        np.asarray(purity_vals, dtype=float),
    )


def spatial_round_robin(indices: np.ndarray, groups: np.ndarray, cap: int) -> np.ndarray:
    """Deterministic group-balanced cap so one spatial block cannot dominate a class."""
    by_group = defaultdict(list)
    for idx in sorted(map(int, indices)):
        by_group[int(groups[idx])].append(idx)
    keys = sorted(by_group)
    selected = []
    cursor = 0
    while len(selected) < min(cap, len(indices)):
        progress = False
        for g in keys:
            if cursor < len(by_group[g]):
                selected.append(by_group[g][cursor])
                progress = True
                if len(selected) >= min(cap, len(indices)):
                    break
        if not progress:
            break
        cursor += 1
    return np.asarray(selected, dtype=int)


def filter_classes_and_cap(
    X,
    labels,
    coords,
    groups,
    purity_vals,
    min_patches=25,
    min_groups=5,
    max_per_class=60,
):
    keep_classes = []
    audit = []
    for c in sorted(np.unique(labels)):
        ii = np.flatnonzero(labels == c)
        ng = len(np.unique(groups[ii]))
        audit.append(
            dict(
                original_label=int(c),
                class_name=IP_CLASS_NAMES.get(int(c), f"Class {c}"),
                candidate_patches=len(ii),
                spatial_groups=ng,
                eligible=(len(ii) >= min_patches and ng >= min_groups),
            )
        )
        if len(ii) >= min_patches and ng >= min_groups:
            keep_classes.append(int(c))
    if len(keep_classes) < 3:
        raise RuntimeError(
            f"Only {len(keep_classes)} classes meet min_patches={min_patches}, "
            f"min_groups={min_groups}; relax extraction settings only after inspecting the audit."
        )
    selected = []
    for c in keep_classes:
        ii = np.flatnonzero(labels == c)
        selected.extend(spatial_round_robin(ii, groups, max_per_class).tolist())
    selected = np.asarray(sorted(selected), dtype=int)
    class_map = {c: k for k, c in enumerate(keep_classes)}
    y = np.asarray([class_map[int(v)] for v in labels[selected]], dtype=int)
    return (
        X[selected],
        y,
        coords[selected],
        groups[selected],
        purity_vals[selected],
        keep_classes,
        pd.DataFrame(audit),
    )


def purge_nearby(train_idx, hold_idx, coords, guard_px):
    train_idx = np.asarray(train_idx, dtype=int)
    hold_idx = np.asarray(hold_idx, dtype=int)
    if guard_px <= 0 or len(train_idx) == 0 or len(hold_idx) == 0:
        return train_idx
    A = coords[train_idx]
    B = coords[hold_idx]
    # Chebyshev distance is appropriate for square spatial patches/guard zones.
    d = np.max(np.abs(A[:, None, :] - B[None, :, :]), axis=2)
    return train_idx[np.min(d, axis=1) > guard_px]


def _class_complete(y, idx):
    return set(np.unique(y[idx])) == set(np.unique(y))


def make_outer_splits(y, groups, coords, repeats=5, n_splits=5, guard_px=6):
    """Find repeated SGKF splits where purge retains every class in train and test."""
    splits = []
    audit = []
    for rep in range(repeats):
        chosen = None
        for attempt in range(100):
            seed = SEED + 10000 * rep + attempt
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            candidate = []
            ok = True
            for fold, (tr0, te) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
                tr = purge_nearby(tr0, te, coords, guard_px)
                if not _class_complete(y, tr) or not _class_complete(y, te):
                    ok = False
                    break
                candidate.append((tr, te, len(tr0)))
            if ok:
                chosen = (seed, candidate)
                break
        if chosen is None:
            raise RuntimeError(
                "Could not construct class-complete spatial outer folds after 100 attempts. "
                "Try fewer folds, a smaller guard band, or a lower min_patches threshold."
            )
        seed, candidate = chosen
        rep_splits = []
        for fold, (tr, te, n_before) in enumerate(candidate):
            rep_splits.append((tr, te))
            audit.append(
                dict(
                    repeat=rep,
                    fold=fold,
                    seed=seed,
                    train_before_purge=n_before,
                    train_after_purge=len(tr),
                    test_n=len(te),
                    train_groups=len(np.unique(groups[tr])),
                    test_groups=len(np.unique(groups[te])),
                    guard_px=guard_px,
                )
            )
        splits.append(rep_splits)
    return splits, pd.DataFrame(audit)


def make_inner_splits(y, groups, coords, outer_tr, seed, n_splits=3, guard_px=6):
    yy = y[outer_tr]
    gg = groups[outer_tr]
    cc = coords[outer_tr]
    for attempt in range(100):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + attempt)
        candidate = []
        ok = True
        for ai0, bi in cv.split(np.zeros(len(yy)), yy, gg):
            # Purge inner-training positions near inner-validation positions.
            ai = purge_nearby(ai0, bi, cc, guard_px)
            if not _class_complete(yy, ai) or not _class_complete(yy, bi):
                ok = False
                break
            candidate.append((ai, bi))
        if ok:
            return candidate
    raise RuntimeError("Could not construct valid inner spatial folds after 100 attempts.")


def macro_auc(y, score):
    classes = np.arange(len(np.unique(y)))
    Y = label_binarize(y, classes=classes)
    vals = []
    for k in range(len(classes)):
        if len(np.unique(Y[:, k])) < 2:
            continue
        vals.append(roc_auc_score(Y[:, k], score[:, k]))
    return float(np.mean(vals)) if vals else float("nan")


def build_hsi_candidates(X, decs, cp_reps_by_rank, ranks):
    N = X[0].ndim
    flat = normalize_rows(X.reshape(len(X), -1))
    fam = {}
    fam["Vector RBF"] = {f"gamma={g}": rbf_gram(flat, g) for g in [0.1, 0.5, 2.0, 8.0]}
    # Domain baseline: use only the center-pixel spectrum from the same spectrally binned patch.
    c0, c1 = X.shape[1] // 2, X.shape[2] // 2
    spec = normalize_rows(X[:, c0, c1, :])
    fam["Spectral RBF"] = {f"gamma={g}": rbf_gram(spec, g) for g in [0.1, 0.5, 2.0, 8.0]}
    fam["Tucker linear"] = {f"rank={r}": tucker_linear_gram(decs, r) for r in ranks}
    fam["WSEK"] = {}
    pgrid = sorted(set(P_EXTRA + [1.0 / N]))
    for r in ranks:
        for p in pgrid:
            for g in G_GRID:
                fam["WSEK"][f"rank={r};p={p:.4g};g={g}"] = wsek_gram(decs, r, g, p)
    fam["CW Gaussian"] = {}
    fam["CW Mexican Hat"] = {}
    for r in ranks:
        for a in A_GRID:
            fam["CW Gaussian"][f"rank={r};a={a}"] = exact_cw_gram(decs, r, a, "gaussian", batch=12)
            fam["CW Mexican Hat"][f"rank={r};a={a}"] = exact_cw_gram(decs, r, a, "mexhat", batch=12)
    fam["DuSK"] = {}
    for R, reps in cp_reps_by_rank.items():
        for g in G_GRID:
            fam["DuSK"][f"CP-rank={R};g={g}"] = dusk_gram(reps, R, g)
    return fam


def nested_multiclass(y, groups, coords, candidates, outer_splits, guard_px=6, inner_folds=3):
    n = len(y)
    Kcls = len(np.unique(y))
    rows, sels, class_rows = [], [], []
    for rep, folds in enumerate(outer_splits):
        pred = np.full(n, -1, dtype=int)
        score = np.full((n, Kcls), np.nan, dtype=float)
        for fold, (tr, te) in enumerate(folds):
            inner = make_inner_splits(
                y, groups, coords, tr, SEED + 500000 + rep * 1000 + fold,
                n_splits=inner_folds, guard_px=guard_px,
            )
            best = (-np.inf, None, None)
            for key, K in candidates.items():
                for C in C_GRID:
                    vals = []
                    for ai, bi in inner:
                        a = tr[ai]
                        b = tr[bi]
                        clf = SVC(kernel="precomputed", C=C, decision_function_shape="ovr", max_iter=30000, tol=1e-4)
                        clf.fit(K[np.ix_(a, a)], y[a])
                        vals.append(balanced_accuracy_score(y[b], clf.predict(K[np.ix_(b, a)])))
                    v = float(np.mean(vals))
                    if v > best[0] + 1e-12:
                        best = (v, key, C)
            v, key, C = best
            K = candidates[key]
            clf = SVC(kernel="precomputed", C=C, decision_function_shape="ovr", max_iter=30000, tol=1e-4)
            clf.fit(K[np.ix_(tr, tr)], y[tr])
            pred[te] = clf.predict(K[np.ix_(te, tr)])
            s = clf.decision_function(K[np.ix_(te, tr)])
            if s.ndim == 1:
                s = np.column_stack([-s, s])
            score[te] = s
            sels.append(
                dict(repeat=rep, fold=fold, setting=key, C=C, inner_balanced_accuracy=v,
                     train_n=len(tr), test_n=len(te))
            )
        if np.any(pred < 0) or np.any(~np.isfinite(score)):
            raise RuntimeError("Some outer predictions/scores were not populated.")
        rows.append(
            dict(
                repeat=rep,
                accuracy=accuracy_score(y, pred),
                balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average="macro"),
                macro_auc_ovr=macro_auc(y, score),
            )
        )
        cm = confusion_matrix(y, pred, labels=np.arange(Kcls))
        recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
        for k, val in enumerate(recall):
            class_rows.append(dict(repeat=rep, class_index=k, recall=float(val), support=int(cm[k].sum())))
    return pd.DataFrame(rows), pd.DataFrame(sels), pd.DataFrame(class_rows)


def summarize_metrics(df, method):
    out = []
    tcrit = float(student_t.ppf(0.975, len(df) - 1)) if len(df) > 1 else float("nan")
    for m in ["accuracy", "balanced_accuracy", "macro_f1", "macro_auc_ovr"]:
        x = df[m].to_numpy(float)
        sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
        out.append(
            dict(
                method=method,
                metric=m,
                mean=float(x.mean()),
                sd=sd,
                ci95_half=float(tcrit * sd / math.sqrt(len(x))) if len(x) else float("nan"),
            )
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=HERE.parent / "data")
    ap.add_argument("--out-dir", type=Path, default=HERE.parent / "results" / "hsi_v8")
    ap.add_argument("--patch-size", type=int, default=3)
    ap.add_argument("--purity", type=float, default=7 / 9)
    ap.add_argument("--spectral-bins", type=int, default=40)
    ap.add_argument("--block-size", type=int, default=15)
    ap.add_argument("--guard-px", type=int, default=6)
    ap.add_argument("--min-patches", type=int, default=25)
    ap.add_argument("--min-groups", type=int, default=8)
    ap.add_argument("--max-per-class", type=int, default=60)
    ap.add_argument("--outer-folds", type=int, default=4)
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    cube, gt, data_hashes = load_indian_pines(args.data_dir)
    raw_shape = tuple(map(int, cube.shape))
    X, lab, coords, groups, pur = extract_nonoverlap_patches(
        cube, gt, patch_size=args.patch_size, purity=args.purity,
        spectral_bins=args.spectral_bins, block_size=args.block_size,
    )
    X, y, coords, groups, pur, kept_labels, audit = filter_classes_and_cap(
        X, lab, coords, groups, pur,
        min_patches=args.min_patches, min_groups=args.min_groups,
        max_per_class=args.max_per_class,
    )
    audit.to_csv(args.out_dir / "hsi_class_eligibility_audit.csv", index=False)

    patch_rows = []
    for k, orig in enumerate(kept_labels):
        ii = np.flatnonzero(y == k)
        patch_rows.append(
            dict(
                class_index=k,
                original_label=orig,
                class_name=IP_CLASS_NAMES.get(orig, str(orig)),
                selected_patches=len(ii),
                selected_groups=len(np.unique(groups[ii])),
                mean_patch_purity=float(pur[ii].mean()),
            )
        )
    pd.DataFrame(patch_rows).to_csv(args.out_dir / "hsi_selected_class_summary.csv", index=False)

    outer_splits, split_audit = make_outer_splits(
        y, groups, coords, repeats=args.repeats, n_splits=args.outer_folds, guard_px=args.guard_px
    )
    split_audit.to_csv(args.out_dir / "hsi_spatial_split_audit.csv", index=False)
    split_class_rows = []
    for rep, folds in enumerate(outer_splits):
        for fold, (tr, te) in enumerate(folds):
            for k in range(len(kept_labels)):
                split_class_rows.append(dict(
                    repeat=rep, fold=fold, class_index=k,
                    train_count=int(np.sum(y[tr] == k)), test_count=int(np.sum(y[te] == k)),
                ))
    pd.DataFrame(split_class_rows).to_csv(args.out_dir / "hsi_outer_fold_class_counts.csv", index=False)

    # The spectral unfolding of a p x p x B patch has rank at most p^2; retain a
    # deliberately wider spectral grid than the RGB experiment so HSI information is not
    # artificially squeezed into rank 2.
    max_spec = min(8, X.shape[-1], args.patch_size * args.patch_size)
    ranks = [
        (2, 2, min(3, max_spec)),
        (3, 3, min(5, max_spec)),
        (3, 3, max_spec),
    ]
    ranks = list(dict.fromkeys(ranks))
    max_rank = tuple(max(r[k] for r in ranks) for k in range(3))

    th0 = time.perf_counter()
    decs = [hosvd(x, max_rank) for x in X]
    hosvd_seconds = time.perf_counter() - th0
    cp_reps = {}
    cp_seconds = {}
    # CP rank cannot exceed the 3-pixel spatial mode dimensions in a 3x3 patch.
    cp_ranks = [2, 3]
    for R in cp_ranks:
        c0 = time.perf_counter()
        cp_reps[R] = [cp_decompose(x, R) for x in X]
        cp_seconds[str(R)] = time.perf_counter() - c0

    k0 = time.perf_counter()
    fam = build_hsi_candidates(X, decs, cp_reps, ranks)
    kernel_seconds = time.perf_counter() - k0

    repeat_frames, sel_frames, class_frames, summary = [], [], [], []
    for method, candidates in fam.items():
        print(f"HSI CV: {method} ({len(candidates)} settings)", flush=True)
        rd, sd, cd = nested_multiclass(y, groups, coords, candidates, outer_splits, guard_px=args.guard_px, inner_folds=args.inner_folds)
        rd.insert(0, "method", method)
        sd.insert(0, "method", method)
        cd.insert(0, "method", method)
        repeat_frames.append(rd)
        sel_frames.append(sd)
        class_frames.append(cd)
        summary.extend(summarize_metrics(rd, method))

    repeat_df = pd.concat(repeat_frames, ignore_index=True)
    sel_df = pd.concat(sel_frames, ignore_index=True)
    class_df = pd.concat(class_frames, ignore_index=True)
    summary_df = pd.DataFrame(summary)
    repeat_df.to_csv(args.out_dir / "hsi_repeat_metrics.csv", index=False)
    sel_df.to_csv(args.out_dir / "hsi_hyperparameter_selections.csv", index=False)
    class_df.to_csv(args.out_dir / "hsi_classwise_recall.csv", index=False)
    summary_df.to_csv(args.out_dir / "hsi_metric_summary.csv", index=False)

    # Paired repeat-level effects against vector RBF, matching the audit style in v7.
    piv = repeat_df.pivot(index="repeat", columns="method", values="balanced_accuracy")
    effects = []
    ref = piv["Vector RBF"]
    tcrit = float(student_t.ppf(0.975, len(ref) - 1)) if len(ref) > 1 else float("nan")
    for method in piv.columns:
        if method == "Vector RBF":
            continue
        d = (piv[method] - ref).dropna()
        mean = float(d.mean())
        sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
        half = float(tcrit * sd / math.sqrt(len(d))) if len(d) else float("nan")
        effects.append(dict(method=method, mean_difference_vs_vector_rbf=mean,
                            ci95_low=mean-half, ci95_high=mean+half))
    pd.DataFrame(effects).to_csv(args.out_dir / "hsi_paired_repeat_effects_vs_vector_rbf.csv", index=False)

    metadata = dict(
        dataset="Indian Pines corrected",
        raw_shape=raw_shape,
        source_bands=int(raw_shape[-1]),
        tensor_shape=list(map(int, X.shape[1:])),
        n_samples=int(len(y)),
        n_classes=int(len(kept_labels)),
        retained_original_labels=list(map(int, kept_labels)),
        retained_class_names=[IP_CLASS_NAMES.get(int(c), str(c)) for c in kept_labels],
        patch_size=args.patch_size,
        patch_purity_threshold=args.purity,
        spectral_bins=args.spectral_bins,
        spectral_binning="deterministic adjacent-band mean; no cross-sample fitting",
        spatial_block_size=args.block_size,
        guard_px=args.guard_px,
        max_per_class=args.max_per_class,
        outer_folds=args.outer_folds,
        repeats=args.repeats,
        inner_folds=args.inner_folds,
        primary_metric="balanced_accuracy",
        ranks=[list(map(int, r)) for r in ranks],
        cp_ranks=cp_ranks,
        data_sha256=data_hashes,
        hosvd_seconds=hosvd_seconds,
        cp_seconds=cp_seconds,
        kernel_precompute_seconds=kernel_seconds,
        total_seconds=time.perf_counter() - t0,
        seed=SEED,
    )
    with open(args.out_dir / "hsi_run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("\nHSI summary (balanced accuracy):")
    print(summary_df[summary_df.metric == "balanced_accuracy"].sort_values("mean", ascending=False).to_string(index=False))
    print(f"\nOutputs: {args.out_dir}")


if __name__ == "__main__":
    main()
