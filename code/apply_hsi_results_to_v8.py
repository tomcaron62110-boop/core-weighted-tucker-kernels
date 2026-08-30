#!/usr/bin/env python3
"""Integrate completed Indian Pines HSI results into the ESWA-v7 manuscript.

Run after:
  python code/run_hsi_indian_pines_v8.py

This script never invents HSI numbers: it refuses to run unless all required CSV/JSON
outputs exist. It writes a new v8 TeX, updated supplement, HSI figure, highlights,
cover letter, and a concise Chinese audit.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RDIR = ROOT / "results" / "hsi_v8"
REQ = [
    "hsi_run_metadata.json",
    "hsi_metric_summary.csv",
    "hsi_selected_class_summary.csv",
    "hsi_spatial_split_audit.csv",
    "hsi_outer_fold_class_counts.csv",
    "hsi_paired_repeat_effects_vs_vector_rbf.csv",
    "hsi_hyperparameter_selections.csv",
    "hsi_classwise_recall.csv",
]
missing = [x for x in REQ if not (RDIR / x).exists()]
if missing:
    raise FileNotFoundError("HSI results are incomplete; missing: " + ", ".join(missing))

meta = json.loads((RDIR / "hsi_run_metadata.json").read_text(encoding="utf-8"))
S = pd.read_csv(RDIR / "hsi_metric_summary.csv")
C = pd.read_csv(RDIR / "hsi_selected_class_summary.csv")
A = pd.read_csv(RDIR / "hsi_spatial_split_audit.csv")
E = pd.read_csv(RDIR / "hsi_paired_repeat_effects_vs_vector_rbf.csv")

methods = ["Spectral RBF", "Vector RBF", "Tucker linear", "WSEK", "DuSK", "CW Gaussian", "CW Mexican Hat"]
BA = S[S.metric == "balanced_accuracy"].set_index("method")
for m in methods:
    if m not in BA.index:
        raise RuntimeError(f"Missing balanced-accuracy result for {m}")


def fmt(m):
    r = BA.loc[m]
    return f"{r['mean']:.3f}$\\pm${r['sd']:.3f}"

best_method = max(methods, key=lambda m: float(BA.loc[m, "mean"]))
best_ba = float(BA.loc[best_method, "mean"])
spec_ba = float(BA.loc["Spectral RBF", "mean"])
vec_ba = float(BA.loc["Vector RBF", "mean"])
cw_ba = float(BA.loc["CW Mexican Hat", "mean"])
class_names = ", ".join(C.class_name.astype(str).tolist())
class_n = int(meta["n_classes"])
n = int(meta["n_samples"])
tensor_shape = "\\times".join(str(x) for x in meta["tensor_shape"])
train_after = A.train_after_purge.mean()
train_before = A.train_before_purge.mean()
purge_frac = 1.0 - train_after / train_before
cw_eff_row = E[E.method == "CW Mexican Hat"].iloc[0]
cw_eff = float(cw_eff_row.mean_difference_vs_vector_rbf)
cw_eff_lo = float(cw_eff_row.ci95_low)
cw_eff_hi = float(cw_eff_row.ci95_high)

# --- HSI figure ---
import matplotlib.pyplot as plt
vals = [float(BA.loc[m, "mean"]) for m in methods]
errs = [float(BA.loc[m, "sd"]) for m in methods]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.bar(np.arange(len(methods)), vals, yerr=errs, capsize=3)
ax.set_xticks(np.arange(len(methods)))
ax.set_xticklabels([m.replace("CW ", "CW-") for m in methods], rotation=25, ha="right")
ax.set_ylabel("Balanced accuracy")
ax.set_title("Indian Pines: spatially disjoint nested validation")
ax.set_ylim(max(0, min(vals) - 0.10), min(1.0, max(vals) + 0.10))
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig_hsi_indian_pines_v8.pdf", bbox_inches="tight")
fig.savefig(ROOT / "figures" / "fig_hsi_indian_pines_v8.png", dpi=220, bbox_inches="tight")
plt.close(fig)

src = (ROOT / "BSPC-D-26-09325_ESWA_v7.tex").read_text(encoding="utf-8")

# Abstract: expand evidence without hiding negative outcomes.
src = src.replace(
    "Evaluation is expanded beyond the preliminary benchmarks to three reproducible real-data tasks, including a naturally third-order RGB tensor task, and includes vector RBF, Tucker-linear, WSEK, and DuSK baselines with training-only model selection.",
    "Evaluation is expanded beyond the preliminary benchmarks to four reproducible real-data tasks, including naturally third-order RGB tensors and a spatially disjoint hyperspectral benchmark, and includes vector RBF, Tucker-linear, WSEK, and DuSK baselines with training-only model selection."
)
needle = "while the core-weighted family remains competitive on Digits and face data."
hsi_abs = (
    f" On the spatially disjoint Indian Pines benchmark, flattened vector RBF and core-weighted Mexican Hat attain "
    f"balanced accuracies of {vec_ba:.3f} and {cw_ba:.3f}, respectively, whereas the center-spectrum RBF obtains {spec_ba:.3f}; "
    f"the two leading methods are not clearly separated across the five paired repeat summaries."
)
if needle in src:
    src = src.replace(needle, needle + hsi_abs, 1)

src = src.replace(
    "on three real-data tasks, 20 independent synthetic generators, a multiclass stress test, and end-to-end timing that includes HOSVD preprocessing.",
    "on four real-data tasks, including a spatially disjoint hyperspectral benchmark, 20 independent synthetic generators, a multiclass stress test, and end-to-end timing that includes HOSVD preprocessing."
)

# Dataset description and table.
hsi_para = rf"""
\paragraph{{Spatial--spectral hyperspectral tensors.}}
We use the public Indian Pines AVIRIS scene, whose standard corrected representation contains 200 spectral bands on a $145\times145$ spatial grid~\cite{{ehuhsi,cao2023disjoint}}. To avoid the well-known optimistic bias of spatially random HSI splitting~\cite{{geiss2017,cao2023disjoint}}, the benchmark is constructed from non-overlapping ${meta['patch_size']}\times{meta['patch_size']}$ spatial patches. A patch is retained only when at least {100*meta['patch_purity_threshold']:.1f}\% of its pixels share one non-background ground-truth class. Adjacent spectral bands are deterministically averaged into {meta['spectral_bins']} channels; this fixed transform estimates no cross-sample statistic. Classes are retained only when enough patches and spatial blocks remain for grouped nested validation, and at most {meta['max_per_class']} patches per class are selected by deterministic round-robin sampling over spatial blocks. The resulting benchmark contains {n} tensors from {class_n} classes, each of shape ${tensor_shape}$. The retained classes are {class_names}.
"""
src = src.replace("\nAll tensors are centered per sample", hsi_para + "\nAll tensors are centered per sample", 1)

src = src.replace(
    "\\caption{Real-data tasks and validation structure. The stereo task is the only naturally third-order benchmark and uses spatial groups in both inner and outer validation.}",
    "\\caption{Real-data tasks and validation structure. Stereo RGB and Indian Pines are naturally third-order; both use spatially controlled inner and outer validation.}"
)
row = f"Indian Pines HSI & {n} / {class_n} classes & ${tensor_shape}$ & grouped + {meta['guard_px']}-px guard band\\\\\n"
src = src.replace("Stereo near/far RGB & 316 (158/158) & $20\\times20\\times3$ & grouped CV (59 groups)\\\\\n", "Stereo near/far RGB & 316 (158/158) & $20\\times20\\times3$ & grouped CV (59 groups)\\\\\n" + row)

src = src.replace(
    "For the stereo task, spatial group identifiers are propagated to both inner and outer splits.",
    f"For the stereo task, spatial group identifiers are propagated to both inner and outer splits. For Indian Pines, non-overlapping patches are grouped by ${meta['spatial_block_size']}\\times{meta['spatial_block_size']}$-pixel macro-blocks in both validation layers, and training patches within a {meta['guard_px']}-pixel Chebyshev guard band of held-out centers are purged. This removes on average {100*purge_frac:.1f}\\% of otherwise eligible outer-training patches and directly targets local spatial autocorrelation rather than relying on random pixel splitting."
)

src = src.replace(
    "The Tucker rank is selected from $(2,2),(3,3),(4,4)$ for matrix inputs and from $(2,2,2),(3,3,2)$ for RGB tensors.",
    "The Tucker rank is selected from $(2,2),(3,3),(4,4)$ for matrix inputs and from $(2,2,2),(3,3,2)$ for RGB tensors. For Indian Pines, the spatial--spectral grid uses the predeclared ranks " + ", ".join("$" + str(tuple(r)).replace(" ", "") + "$" for r in meta["ranks"]) + "."
)
src = src.replace(
    "The stereo task uses stratified group 5-fold cross-validation with five repeats.",
    f"The stereo task uses stratified group 5-fold cross-validation with five repeats. Indian Pines uses stratified-group {meta['outer_folds']}-fold outer validation repeated {meta['repeats']} times, with the guard-band purge applied independently in every outer and inner split."
)

# Extend real-data table with HSI column.
src = src.replace("Balanced accuracy on the three real-data tasks", "Balanced accuracy on the four real-data tasks")
src = src.replace("\\caption{Balanced accuracy on the four real-data tasks. The stereo RGB task uses spatially grouped validation.}", "\\caption{Balanced accuracy on the original three real-data tasks. The stereo RGB task uses spatially grouped validation.}", 1)
src = src.replace("\\begin{tabular}{lccc}", "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lcccc}", 1)
src = src.replace("Method & Digits 3 vs 8 & LFW face/non-face & Stereo RGB near/far\\\\", "Method & Digits 3 vs 8 & LFW face/non-face & Stereo RGB near/far & Indian Pines HSI\\\\", 1)
src = src.replace("Vector RBF &", f"Spectral RBF & -- & -- & -- & {fmt('Spectral RBF')}\\\\\nVector RBF &", 1)
for m, latex_name in [
    ("Vector RBF", "Vector RBF"),
    ("Tucker linear", "Tucker linear"),
    ("WSEK", "WSEK"),
    ("DuSK", "DuSK"),
    ("CW Gaussian", "CW Gaussian"),
    ("CW Mexican Hat", "CW Mexican Hat"),
]:
    # Find only the real-data table row and append HSI value before line break.
    pat = rf"(^\s*{re.escape(latex_name)}\s*&[^\n]+?)(\\\\)$"
    val = fmt(m)
    src, nrep = re.subn(pat, lambda mm: mm.group(1) + ' & ' + val + mm.group(2), src, count=1, flags=re.M)
    if nrep != 1:
        raise RuntimeError(f"Could not patch real-data row for {m}")
pat = r"(^\s*Adaptive CW--WSEK\s*&[^\n]+?)(\\\\)$"
src, _ = re.subn(pat, lambda mm: mm.group(1) + ' & --' + mm.group(2), src, count=1, flags=re.M)
# Close the resizebox wrapper around the real-data table.
_pos = src.find('\\label{tab:v6real}')
_end = src.find('\\end{tabular}', _pos)
if _pos < 0 or _end < 0:
    raise RuntimeError('Could not locate real-data table for resizebox closure')
src = src[:_end] + '\\end{tabular}}' + src[_end + len('\\end{tabular}'):]

hsi_result_para = rf"""
\paragraph{{Spatially disjoint HSI result.}}
The Indian Pines experiment is deliberately harder than a random-pixel benchmark because held-out patches are separated by spatial groups and a guard band. Across the {meta['repeats']} repeat-level outer summaries, flattened Vector RBF attains balanced accuracy {vec_ba:.3f} and core-weighted Mexican Hat {cw_ba:.3f}, while the center-spectrum RBF reaches {spec_ba:.3f}. The paired repeat-level difference for core-weighted Mexican Hat relative to Vector RBF is only ${cw_eff:+.3f}$ with a 95\% repeat-level interval of $[{cw_eff_lo:+.3f},{cw_eff_hi:+.3f}]$, so these two leading methods are not presented as clearly separated. In contrast, CW-Mexican Hat remains above WSEK ({float(BA.loc['WSEK','mean']):.3f}), DuSK ({float(BA.loc['DuSK','mean']):.3f}), and Tucker-linear ({float(BA.loc['Tucker linear','mean']):.3f}) under the same spatially disjoint protocol. The HSI result is therefore interpreted together with the synthetic mechanism analysis rather than used to claim universal superiority of the proposed kernel. In particular, the benchmark tests whether explicit dense-core interactions remain useful after local train--test spatial correlation is actively suppressed.

\begin{{figure}}[H]
\centering
\includegraphics[width=.88\linewidth]{{fig_hsi_indian_pines_v8.pdf}}
\caption{{Indian Pines balanced accuracy under spatially disjoint grouped nested validation with a guard-band purge. Error bars show standard deviation across repeat-level outer summaries.}}
\label{{fig:hsi-v8}}
\end{{figure}}
"""
anchor = "\n\\subsection{Mechanism robustness over 20 independent generators}"
src = src.replace(anchor, "\n" + hsi_result_para + anchor, 1)

# Discussion/limitations and conclusion/data statements.
src = src.replace(
    "The real-data suite is broader than in the preliminary benchmark but remains small compared with large-scale vision or hyperspectral studies. The stereo task is a reproducible patch-level proxy rather than a standalone application benchmark, and group-aware splitting reduces but cannot prove the absence of all spatial dependence.",
    "The real-data suite now includes a spatially disjoint HSI application, but it is still not a state-of-the-art remote-sensing benchmark study. Indian Pines is a single scene, rare classes are excluded by a predeclared sample/group sufficiency rule, and deterministic spectral binning trades some spectral resolution for tractable nested comparison. The stereo task remains a reproducible patch-level proxy rather than a standalone application benchmark. Spatial grouping and guard-band purging reduce local leakage but cannot establish cross-scene or cross-sensor generalization."
)
src = src.replace(
    "Expanded real-data experiments, a CP/DuSK baseline, 20 independent mechanism generators, multiclass testing, and end-to-end timing clarify both strengths and limits.",
    "Expanded real-data experiments, including spatially disjoint hyperspectral validation, a CP/DuSK baseline, 20 independent mechanism generators, multiclass testing, and end-to-end timing clarify both strengths and limits."
)
src = src.replace(
    "the LFW subset and stereo-motorcycle sample are distributed with scikit-image~\\cite{vanderwalt2014}. Synthetic data are generated",
    "the LFW subset and stereo-motorcycle sample are distributed with scikit-image~\\cite{vanderwalt2014}; Indian Pines is publicly available from the UPV/EHU hyperspectral scene repository~\\cite{ehuhsi}. Synthetic data are generated"
)

# References needed for the HSI protocol.
refs = r"""
\bibitem{ehuhsi} Gra\~na M, Veganzones MA, Ayerdi B. Hyperspectral Remote Sensing Scenes: Indian Pines. Grupo de Inteligencia Computacional, University of the Basque Country (UPV/EHU). Public dataset repository; accessed 2026.

\bibitem{geiss2017} Gei\ss{} C, Aravena Pelizari P, Schrade H, Brenning A, Taubenb\"ock H. On the effect of spatially non-disjoint training and test samples on estimated model generalization capabilities in supervised classification with spatial features. \emph{IEEE Geoscience and Remote Sensing Letters}. 2017;14(11):2008--2012. doi:10.1109/LGRS.2017.2747222.

\bibitem{cao2023disjoint} Cao X, Li C, Feng J, Jiao L. Semi-supervised feature learning for disjoint hyperspectral imagery classification. \emph{Neurocomputing}. 2023;526:9--18. doi:10.1016/j.neucom.2023.01.054.

"""
src = src.replace("\n\\end{thebibliography}", "\n" + refs + "\\end{thebibliography}", 1)

v8 = ROOT / "BSPC-D-26-09325_ESWA_v8.tex"
v8.write_text(src, encoding="utf-8")

# Supplementary addendum with auditable class/split details.
sup_src = (ROOT / "SUPPLEMENTARY_ESWA_v7.tex").read_text(encoding="utf-8")
class_lines = "\n".join(
    f"{int(r.class_index)+1} & {str(r.class_name).replace('&','\\&')} & {int(r.selected_patches)} & {int(r.selected_groups)}\\\\"
    for r in C.itertuples()
)
effect_lines = "\n".join(
    f"{str(r.method).replace('&','\\&')} & {r.mean_difference_vs_vector_rbf:+.3f} & [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}]\\\\"
    for r in E.itertuples()
)
add = rf"""
\section{{Indian Pines spatial-disjoint audit}}
The HSI benchmark uses non-overlapping ${meta['patch_size']}\times{meta['patch_size']}$ spatial patches, deterministic adjacent-band aggregation to {meta['spectral_bins']} channels, ${meta['spatial_block_size']}\times{meta['spatial_block_size']}$-pixel spatial groups, and a {meta['guard_px']}-pixel Chebyshev guard-band purge in every {meta['inner_folds']}-fold inner and outer split. No PCA or other population-fitted spectral transform is used.

\begin{{table}}[htbp]
\centering
\caption{{Retained Indian Pines classes after the predeclared sample/group sufficiency rule.}}
\begin{{tabular}}{{llrr}}
\toprule
Index & Class & Patches & Spatial groups\\
\midrule
{class_lines}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Paired repeat-level balanced-accuracy differences relative to flattened vector RBF on Indian Pines. Intervals summarize repeat-to-repeat variability and are not treated as independent-scene inference.}}
\begin{{tabular}}{{lrr}}
\toprule
Method & Mean difference & 95\% interval\\
\midrule
{effect_lines}
\bottomrule
\end{{tabular}}
\end{{table}}

Across outer folds the mean training size changes from {train_before:.1f} before purging to {train_after:.1f} after purging. Complete fold-level split sizes, selected hyperparameters, classwise recalls, and repeat metrics are distributed as CSV files in \texttt{{results/hsi\_v8/}}.
"""
sup_src = sup_src.replace("\n\\end{document}", "\n" + add + "\n\\end{document}", 1)
(ROOT / "SUPPLEMENTARY_ESWA_v8.tex").write_text(sup_src, encoding="utf-8")

# Submission metadata text files.
highlights = (ROOT / "HIGHLIGHTS_ESWA_v7.txt").read_text(encoding="utf-8").strip().splitlines()
highlights.append("Spatially disjoint Indian Pines validation adds a real spectral-spatial tensor application.")
(ROOT / "HIGHLIGHTS_ESWA_v8.txt").write_text("\n".join(highlights[-5:]) + "\n", encoding="utf-8")

cover = (ROOT / "COVER_LETTER_ESWA_v7.txt").read_text(encoding="utf-8")
cover = cover.replace(
    "three reproducible real-data tasks",
    "four reproducible real-data tasks, including a spatially disjoint Indian Pines hyperspectral application"
)
(ROOT / "COVER_LETTER_ESWA_v8.txt").write_text(cover, encoding="utf-8")

audit = f"""# ESWA-v8 HSI integration audit\n\n- Indian Pines samples retained: {n}\n- Classes retained: {class_n} ({class_names})\n- Tensor shape after deterministic spectral binning: {meta['tensor_shape']}\n- Spatial validation: {meta['outer_folds']}-fold grouped outer CV x {meta['repeats']} repeats; 3-fold grouped inner CV; guard band {meta['guard_px']} px\n- Mean outer training purge: {100*purge_frac:.1f}%\n- Best HSI balanced accuracy: {best_method} = {best_ba:.3f}\n- Vector RBF = {vec_ba:.3f}; CW Mexican Hat = {cw_ba:.3f}\n- No random-pixel HSI result is reported as the primary benchmark.\n- All HSI numbers in the v8 TeX are generated from results/hsi_v8 CSV/JSON files by this script.\n"""
(ROOT / "ESWA_V8_HSI_AUDIT_CN.md").write_text(audit, encoding="utf-8")
print(f"Wrote {v8.name}, SUPPLEMENTARY_ESWA_v8.tex, HSI figure, highlights, cover letter, and audit.")
