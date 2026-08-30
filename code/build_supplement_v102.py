from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
s=(ROOT/'SUPPLEMENTARY_ESWA_v10_1.tex').read_text(encoding='utf-8')
out=ROOT/'SUPPLEMENTARY_ESWA_v10_2.tex'

def rep(old,new,count=None):
    global s
    n=s.count(old)
    if n==0: raise RuntimeError('missing '+old[:80])
    if count is not None and n!=count: raise RuntimeError(f'count {n}: '+old[:80])
    s=s.replace(old,new)

rep(r'\title{Supplementary Material\\Core-Weighted Tucker Kernel Learning for Efficient Tensor Classification}',
    r'\title{Supplementary Material\\Core-Weighted Tucker Kernels for Scalable Tensor Classification}',1)
rep('Aspect & 2022 thesis public record & Initial SSRN posting (29 Jul 2026) & Present manuscript \\\\',
    'Aspect & 2022 thesis public record & Initial SSRN posting (29 Jul 2026; inactive 30 Aug 2026) & Present manuscript \\\\',1)
rep('Evidence used here & Prior art only & Historical results excluded & Four reproducible real tasks, spatially disjoint HSI, mechanism study, multiclass stress test, end-to-end timing \\\\',
    'Evidence used here & Prior art only & Historical results excluded & Four reproducible real tasks, spatially disjoint HSI with guard sensitivity, mechanism study, multiclass stress test, second-/third-order CRFF diagnostics, end-to-end timing \\\\',1)
rep('With linear base kernels these become, respectively, $(g_{\\mathbf m}h_{\\mathbf n})^N$ and $g_{\\mathbf m}h_{\\mathbf n}$ weightings inside the core-pair sum. Hence the present kernel is generally not algebraically equivalent to the initial preprint for $N>1$. The journal manuscript also removes the historical ADNI accuracy and interpretability claims because they do not correspond to the corrected kernel and cannot be regenerated from the archived subject-level provenance.',
    'With linear base kernels these become, respectively, $(g_{\\mathbf m}h_{\\mathbf n})^N$ and $g_{\\mathbf m}h_{\\mathbf n}$ weightings inside the core-pair sum. Hence the present kernel is generally not algebraically equivalent to the initial preprint for $N>1$. The authors made SSRN abstract 7170610 inactive before journal submission; it is referenced only to preserve provenance. The journal manuscript also removes the historical ADNI accuracy and interpretability claims because they do not correspond to the corrected kernel and cannot be regenerated from the archived subject-level provenance.',1)

# Explicitly state fusion is supplementary-only diagnostic.
anchor='\\section{Model-selection audit}\n'
ins='''\\section{Diagnostic fusion retained only in the Supplementary Material}
A validation-selected convex combination $K_\\lambda=\\lambda K_{\\rm CW-MH}+(1-\\lambda)K_{\\rm WSEK}$ with $\\lambda\\in\\{0,.25,.5,.75,1\\}$ was evaluated as a diagnostic of mixed core/subspace information. It is intentionally omitted from the principal method table in the main paper because convex kernel fusion is standard and is not claimed as a contribution. The complete real-data rows and effect sizes remain in this supplement for transparency. On Stereo, the inner validation selected $\\lambda=0$ (pure WSEK) in 21 of 25 outer folds, confirming that this diagnostic does not constitute a distinct consistently superior model family. The synthetic 0.5/0.5 fusion result is likewise retained below as a mechanism diagnostic only.

\\section{Model-selection audit}
'''
rep(anchor,ins,1)

# Stereo third-order CRFF table after LFW table.
st=pd.read_csv(ROOT/'results'/'v10_2'/'stereo_crff_tradeoff.csv')
# select exact,128,256,512,1024,2048,4096
rows=[]
for _,r in st.iterrows():
    D=str(r.D)
    ba=f"{r.balanced_accuracy:.3f}" if D=='exact' else f"{r.balanced_accuracy:.3f} $\\pm$ {r.sd_balanced_accuracy:.3f}"
    auc=f"{r.auc:.3f}" if D=='exact' else f"{r.auc:.3f} $\\pm$ {r.sd_auc:.3f}"
    rows.append(f"{D.capitalize() if D=='exact' else D} & {ba} & {auc} & {r.feature_seconds:.3f} & {r.cv_fit_seconds:.3f} & {r.array_MB:.3f} & {r.rel_kernel_error:.3f}\\\\")
table='''
\\subsection*{Third-order Stereo RGB CRFF diagnostic}
The fixed-setting third-order diagnostic uses rank $(3,3,2)$, $a=1$, the Mexican-Hat base kernel, and the same spatial groups as the main Stereo experiment. Random-feature entries report mean $\\pm$ standard deviation over five random-feature seeds; the grouped CV split is fixed so that variability reflects only the random map. The exact row reports the deterministic fixed-setting kernel.
\\begin{table}[htbp]\\centering
\\footnotesize
\\begin{tabular}{rcccccc}
\\toprule
$D$ & Bal. acc. & AUC & Feature/Gram time (s) & CV fit time (s) & Array MB & Rel. Gram error\\\\
\\midrule
'''+"\n".join(rows)+'''\n\\bottomrule
\\end{tabular}
\\end{table}
The relative Gram error decreases from 0.282 at $D=128$ to 0.048 at $D=4096$. Balanced accuracy rises to 0.628 at $D=4096$ but remains below the exact fixed-setting value 0.652, showing that kernel approximation convergence does not guarantee equally fast classifier convergence on every tensor dataset. Machine-readable values are in \\texttt{results/v10\\_2/stereo\\_crff\\_tradeoff.csv}.
'''
rep('\\section{End-to-end timing}',table+'\n\\section{End-to-end timing}',1)

# Guard sensitivity appended inside Indian Pines audit.
g=pd.read_csv(ROOT/'results'/'v10_2'/'hsi_guard_sensitivity_summary.csv')
# create rows for the two methods feasible + 9 status
lines=[]
for guard in [3,6,9]:
    q=g[g.guard_px==guard]
    if guard in [3,6]:
        for method in ['Vector RBF','CW Mexican Hat']:
            r=q[q.method==method].iloc[0]
            lines.append(f"{guard} & {method} & {r.balanced_accuracy_mean:.3f} $\\pm$ {r.balanced_accuracy_sd:.3f} & {r.mean_train_after_purge:.1f} & feasible\\\\")
    else:
        r=q.iloc[0]
        lines.append(f"9 & -- & -- & {r.mean_train_after_purge:.1f} & inner CV infeasible\\\\")
guardblock='''
\\subsection*{Guard-band sensitivity}
The primary analysis uses a 6-pixel Chebyshev guard band. To test whether this value was implicitly favorable, we repeated the two leading methods with 3-, 6-, and 9-pixel guards while keeping the same 412 patches, class filter, outer-fold count, inner-fold count, and hyperparameter grids. No guard value was selected by performance.
\\begin{table}[htbp]\\centering
\\begin{tabular}{rlrrl}
\\toprule
Guard (px) & Method & Balanced acc. & Mean outer train after purge & Status\\\\
\\midrule
'''+"\n".join(lines)+'''\n\\bottomrule
\\end{tabular}
\\end{table}
At 3 pixels, the mean outer-training pool after purging is 266.9 patches and both methods score higher than under the stricter 6-pixel design. At 6 pixels, the pool falls to 217.6 patches and the two methods are nearly tied. At 9 pixels, the outer grouping/purge can still be formed (mean 161.2 training patches), but the unchanged class-complete three-fold inner validation fails after 100 deterministic split attempts. We therefore report the 9-pixel setting as \\emph{infeasible}, not as a missing or unfavorable score. This audit supports the 6-pixel primary choice as a stringent feasible setting rather than a performance-maximizing one. Full repeat metrics, selections, split audits, and failure logs are provided in \\texttt{results/v10\\_2/}.
'''
rep('\\subsection*{Sampling-sensitivity diagnostic}',guardblock+'\n\\subsection*{Sampling-sensitivity diagnostic}',1)
# label K-STTM samplewise in HSI table
s=s.replace('K-STTM & -0.149 & [-0.201, -0.097]\\\\','K-STTM (samplewise) & -0.149 & [-0.201, -0.097]\\\\')
s=s.replace('Under the same spatially disjoint protocol, K-STTM obtains','Under the same spatially disjoint protocol, K-STTM (samplewise) obtains')
# Repro note outputs
s=s.replace('The accompanying package contains the Python implementation, pinned Python-package versions, repeat-level metrics, outer-fold hyperparameter selections, effect-size summaries, and all CSV tables used for the revised analysis.',
            'The accompanying package contains the Python implementation, pinned Python-package versions, repeat-level metrics, outer-fold hyperparameter selections, effect-size summaries, the Stereo third-order CRFF diagnostic, the Indian Pines guard-band sensitivity/failure audit, and all CSV tables used for the revised analysis.')
out.write_text(s,encoding='utf-8')
print('wrote',out)
