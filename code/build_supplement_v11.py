#!/usr/bin/env python3
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
src=ROOT/'SUPPLEMENTARY_ESWA_v10_3.tex'; out=ROOT/'SUPPLEMENTARY_ESWA_v11.tex'; pdir=ROOT/'results'/'pavia_v11'
req=[pdir/'pavia_preflight_metadata.json',pdir/'pavia_metric_summary.csv',pdir/'pavia_paired_repeat_effects_vs_vector_rbf.csv',pdir/'pavia_spatial_split_audit.csv',pdir/'pavia_selected_class_summary.csv',pdir/'pavia_repeat_metrics.csv']
miss=[str(x) for x in req if not x.exists()]
if miss: raise SystemExit('REFUSING TO BUILD V11 SUPPLEMENT WITHOUT REAL PAVIA OUTPUTS: '+', '.join(miss))
meta=json.loads((pdir/'pavia_preflight_metadata.json').read_text()); sm=pd.read_csv(pdir/'pavia_metric_summary.csv'); eff=pd.read_csv(pdir/'pavia_paired_repeat_effects_vs_vector_rbf.csv'); sp=pd.read_csv(pdir/'pavia_spatial_split_audit.csv'); cls=pd.read_csv(pdir/'pavia_selected_class_summary.csv')
sm=sm[sm.metric=='balanced_accuracy'].copy(); sm['method']=sm.method.replace({'K-STTM':'K-STTM (samplewise)'})
s=src.read_text(encoding='utf-8')
s=s.replace('Four reproducible real tasks, spatially disjoint HSI with guard sensitivity,','Five reproducible real tasks, two spatially disjoint HSI scenes plus Indian-Pines guard sensitivity,')
s=s.replace('Four reproducible real tasks,', 'Five reproducible real tasks,')
s=s.replace('The accompanying package contains the Python implementation, pinned Python-package versions, repeat-level metrics, outer-fold hyperparameter selections, effect-size summaries, the Stereo third-order CRFF diagnostic, the Indian Pines guard-band sensitivity/failure audit, and all CSV tables used for the revised analysis.',
            'The accompanying package contains the Python implementation, pinned Python-package versions, repeat-level metrics, outer-fold hyperparameter selections, effect-size summaries, the Stereo third-order CRFF diagnostic, the Indian Pines guard-band sensitivity/failure audit, the Pavia University split/class/model-selection audit, and all CSV tables used for the revised analysis.')
# Insert Pavia section before Indian Pines audit so both HSI audits are adjacent.
anchor='\\section{Indian Pines spatial-disjoint audit}'
rows=[]
for _,r in cls.iterrows(): rows.append(f"{int(r.class_index)+1} & {r.class_name} & {int(r.selected_patches)} & {int(r.selected_groups)}\\\\")
metric_rows=[]
for _,r in sm.sort_values('mean',ascending=False).iterrows(): metric_rows.append(f"{r.method} & {r['mean']:.3f} $\\pm$ {r['sd']:.3f}\\\\")
effect_rows=[]
for _,r in eff.iterrows(): effect_rows.append(f"{r.method} & {r.mean_difference_vs_vector_rbf:+.3f} & [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}]\\\\")
pre=float(sp.train_before_purge.mean()); post=float(sp.train_after_purge.mean()); pct=100*(1-post/pre)
block=fr'''\\section{{Pavia University spatial-disjoint audit}}
The independent Pavia University benchmark was specified before inspecting predictive results. The standard ROSIS cube is $610\\times340\\times103$; non-overlapping $3\\times3$ patches use the same 7/9 purity threshold and deterministic 40-channel adjacent-band aggregation as Indian Pines. Spatial groups are $30\\times30$ pixels, the guard band is 6 pixels, and the same 5-repeat/4-fold outer plus 3-fold inner class-complete protocol is used. A deterministic spatial round-robin cap limits each eligible class to 60 patches. The formal input hashes are recorded in \\texttt{{pavia\_preflight\_metadata.json}}.

\\begin{{table}}[htbp]\\centering
\\caption{{Retained Pavia University classes under the predeclared sufficiency/capping rule.}}
\\begin{{tabular}}{{rlrr}}\\toprule
Index & Class & Patches & Spatial groups\\\\\\midrule
{chr(10).join(rows)}
\\bottomrule\\end{{tabular}}\\end{{table}}

Across outer folds, mean training size changes from {pre:.1f} before guard-band purging to {post:.1f} after purging, a {pct:.1f}\\% reduction. All 5$\\times$4 outer folds and their inner three-fold splits retain every selected class; fold-level counts are distributed as CSV files.

\\begin{{table}}[htbp]\\centering
\\caption{{Pavia University balanced accuracy under spatially disjoint nested validation.}}
\\begin{{tabular}}{{lr}}\\toprule
Method & Balanced accuracy\\\\\\midrule
{chr(10).join(metric_rows)}
\\bottomrule\\end{{tabular}}\\end{{table}}

\\begin{{table}}[htbp]\\centering
\\caption{{Paired repeat-level Pavia University balanced-accuracy differences relative to flattened vector RBF. Intervals describe repeat-to-repeat variability on this fixed scene.}}
\\begin{{tabular}}{{lrr}}\\toprule
Method & Mean difference & 95\\% interval\\\\\\midrule
{chr(10).join(effect_rows)}
\\bottomrule\\end{{tabular}}\\end{{table}}

The Pavia experiment is an independent-scene evaluation, not a cross-scene transfer experiment: all hyperparameters are selected within Pavia training folds and no Indian-Pines information is used for Pavia model fitting. Complete repeat metrics, selections, classwise recall, timings, and spatial split audits are provided under \\texttt{{results/pavia\_v11/}}.

'''
if anchor not in s: raise RuntimeError('missing supplement anchor')
s=s.replace(anchor,block+anchor,1)
out.write_text(s,encoding='utf-8'); print('wrote',out)
