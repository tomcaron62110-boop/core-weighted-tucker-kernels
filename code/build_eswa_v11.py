#!/usr/bin/env python3
"""Integrate real Pavia University results into the ESWA v10.3 manuscript.
Refuses to build if formal Pavia result files are absent.
"""
from pathlib import Path
import json,re
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
src=ROOT/'BSPC-D-26-09325_ESWA_v10_3.tex'; out=ROOT/'BSPC-D-26-09325_ESWA_v11.tex'
pdir=ROOT/'results'/'pavia_v11'
req=[pdir/'pavia_preflight_metadata.json',pdir/'pavia_metric_summary.csv',pdir/'pavia_paired_repeat_effects_vs_vector_rbf.csv',pdir/'pavia_spatial_split_audit.csv',pdir/'pavia_selected_class_summary.csv']
miss=[str(x) for x in req if not x.exists()]
if miss: raise SystemExit('REFUSING TO BUILD V11 WITHOUT REAL PAVIA OUTPUTS: '+', '.join(miss))
meta=json.loads((pdir/'pavia_preflight_metadata.json').read_text())
sm=pd.read_csv(pdir/'pavia_metric_summary.csv'); sm=sm[sm.metric=='balanced_accuracy'].copy()
eff=pd.read_csv(pdir/'pavia_paired_repeat_effects_vs_vector_rbf.csv')
split=pd.read_csv(pdir/'pavia_spatial_split_audit.csv'); cls=pd.read_csv(pdir/'pavia_selected_class_summary.csv')
# verify formal files and expected methods
methods=['Spectral RBF','Vector RBF','Tucker linear','WSEK','DuSK','K-STTM (samplewise)','CW Gaussian','CW Mexican Hat']
sm['method']=sm.method.replace({'K-STTM':'K-STTM (samplewise)'})
if set(methods)-set(sm.method): raise SystemExit('Missing formal Pavia methods: '+str(set(methods)-set(sm.method)))

def val(m):
    r=sm[sm.method==m].iloc[0]; return float(r['mean']),float(r['sd'])
def fmt(m,bold=False):
    a,b=val(m); z=f'{a:.3f}$\\pm${b:.3f}'; return ('\\textbf{'+z+'}') if bold else z
ranked=sm.sort_values('mean',ascending=False).reset_index(drop=True); top=ranked.iloc[0].method; topv=float(ranked.iloc[0]['mean'])
cwmh=val('CW Mexican Hat')[0]; vr=val('Vector RBF')[0]
e_cw=eff[eff.method=='CW Mexican Hat'].iloc[0]
mean_before=float(split.train_before_purge.mean()); mean_after=float(split.train_after_purge.mean()); purge_pct=100*(1-mean_after/mean_before)
class_names=', '.join(cls.class_name.astype(str).tolist())

s=src.read_text(encoding='utf-8')
def rep(old,new,count=None):
    global s
    n=s.count(old)
    if n==0: raise RuntimeError('missing anchor: '+old[:120])
    if count is not None and n!=count: raise RuntimeError(f'anchor count {n}!={count}: '+old[:80])
    s=s.replace(old,new)
# Abstract / contribution count
s=s.replace('on four reproducible real-data tasks.','on five reproducible real-data tasks, including two independently evaluated hyperspectral scenes.')
s=s.replace('On spatially disjoint Indian Pines, core-weighted Mexican Hat reaches balanced accuracy 0.513 versus 0.519 for a vector radial-basis-function (RBF) kernel and exceeds the tested Tucker, canonical-polyadic, and tensor-train baselines under the same leakage-controlled protocol.',
            f'On spatially disjoint Indian Pines, core-weighted Mexican Hat reaches balanced accuracy 0.513 versus 0.519 for a vector radial-basis-function (RBF) kernel. On the independent ROSIS Pavia University scene, the same predeclared spatially disjoint protocol yields {cwmh:.3f} for core-weighted Mexican Hat and {vr:.3f} for vector RBF; the strongest tested method reaches {topv:.3f} ({top}).')
s=s.replace('on four real-data tasks, including a spatially disjoint hyperspectral benchmark with guard-band sensitivity,',
            'on five real-data tasks, including two independently evaluated spatially disjoint hyperspectral scenes plus guard-band sensitivity on Indian Pines,')
# Dataset text insertion
anchor='The resulting benchmark contains 412 tensors from 7 classes, each of shape $3\\times3\\times40$. The retained classes are Corn-notill, Corn-mintill, Grass-trees, Soybean-notill, Soybean-mintill, Soybean-clean, Woods.\n\nAll tensors are centered per sample'
pavia_par=(f'The resulting benchmark contains 412 tensors from 7 classes, each of shape $3\\times3\\times40$. The retained classes are Corn-notill, Corn-mintill, Grass-trees, Soybean-notill, Soybean-mintill, Soybean-clean, Woods.\n\n'
           f'\\paragraph{{Independent Pavia University HSI scene.}}\n'
           f'To test whether the HSI conclusions persist beyond one AVIRIS agricultural scene, we additionally use the standard ROSIS Pavia University urban scene, with $610\\times340$ pixels, 103 retained spectral bands, and nine ground-truth classes~\\cite{{ehuhsi}}. Before inspecting predictive results, we predeclared the same non-overlapping $3\\times3$ patch size, 77.8\\% purity rule, 40-channel deterministic adjacent-band averaging, 6-pixel Chebyshev guard band, class-sufficiency rule, and 60-patch-per-class spatial round-robin cap used for Indian Pines. Because the Pavia scene is substantially larger, spatial groups use $30\\times30$-pixel macro-blocks. The resulting benchmark contains {meta["n_samples"]} tensors from {meta["n_classes"]} classes, each of shape $3\\times3\\times40$. Retained classes are {class_names}.\n\nAll tensors are centered per sample')
rep(anchor,pavia_par,1)
# Dataset table
s=s.replace('\\caption{Real-data tasks and validation structure. Stereo RGB and Indian Pines are naturally third-order; both use spatially controlled inner and outer validation.}',
            '\\caption{Real-data tasks and validation structure. Stereo RGB and both HSI scenes are naturally third-order; spatially structured tasks use controlled inner and outer validation.}')
s=s.replace('Indian Pines HSI & 412 / 7 classes & $3\\times3\\times40$ & grouped + 6-px guard band\\\\\n',
            f'Indian Pines HSI & 412 / 7 classes & $3\\times3\\times40$ & grouped + 6-px guard band\\\\\nPavia University HSI & {meta["n_samples"]} / {meta["n_classes"]} classes & $3\\times3\\times40$ & grouped + 6-px guard band\\\\\n')
# Leakage paragraph and ranks / validation
s=s.replace('For Indian Pines, non-overlapping patches are grouped by $15\\times15$-pixel macro-blocks in both validation layers, and training patches within a 6-pixel Chebyshev guard band of held-out centers are purged. This removes on average 29.6\\% of otherwise eligible outer-training patches and directly targets local spatial autocorrelation rather than relying on random pixel splitting.',
            f'For Indian Pines, non-overlapping patches are grouped by $15\\times15$-pixel macro-blocks; Pavia University uses $30\\times30$-pixel macro-blocks because of its larger spatial extent. In both HSI scenes, training patches within a 6-pixel Chebyshev guard band of held-out centers are purged in the outer and inner validation layers. The purge removes on average 29.6\\% of otherwise eligible outer-training patches on Indian Pines and {purge_pct:.1f}\\% on Pavia University, directly targeting local spatial autocorrelation rather than relying on random pixel splitting.')
s=s.replace('For Indian Pines, the spatial--spectral grid uses the predeclared ranks $(2,2,3)$, $(3,3,5)$, $(3,3,8)$.',
            'For both HSI scenes, the spatial--spectral grid uses the predeclared ranks $(2,2,3)$, $(3,3,5)$, $(3,3,8)$.')
s=s.replace('Indian Pines uses stratified-group 4-fold outer validation repeated 5 times, with the guard-band purge applied independently in every outer and inner split.',
            'Indian Pines and Pavia University each use stratified-group 4-fold outer validation repeated 5 times, with the guard-band purge applied independently in every outer and inner split.')
# Main result table
s=s.replace('\\caption{Balanced accuracy on the four real-data tasks (mean $\\pm$ standard deviation over five repeat-level nested-CV summaries).}',
            '\\caption{Balanced accuracy on the five real-data tasks (mean $\\pm$ standard deviation over five repeat-level nested-CV summaries).}')
s=s.replace('\\begin{tabular}{lcccc}\n\\toprule\nMethod & Digits 3 vs 8 & LFW face/non-face & Stereo RGB near/far & Indian Pines HSI\\\\',
            '\\begin{tabular}{lccccc}\n\\toprule\nMethod & Digits 3 vs 8 & LFW face/non-face & Stereo RGB near/far & Indian Pines HSI & Pavia University HSI\\\\')
rows={
'Spectral RBF':'Spectral RBF & -- & -- & -- & 0.485$\\pm$0.021',
'Vector RBF':'Vector RBF & \\textbf{0.996$\\pm$0.001} & \\textbf{0.959$\\pm$0.007} & 0.601$\\pm$0.025 & 0.519$\\pm$0.022',
'Tucker linear':'Tucker linear & 0.994$\\pm$0.002 & 0.943$\\pm$0.006 & 0.496$\\pm$0.006 & 0.405$\\pm$0.017',
'WSEK':'WSEK & 0.977$\\pm$0.005 & 0.954$\\pm$0.007 & 0.691$\\pm$0.021 & 0.441$\\pm$0.005',
'DuSK':'DuSK & 0.989$\\pm$0.003 & 0.956$\\pm$0.008 & \\textbf{0.706$\\pm$0.031} & 0.447$\\pm$0.024',
'K-STTM (samplewise)':'K-STTM (samplewise) & 0.982$\\pm$0.004 & 0.941$\\pm$0.010 & 0.683$\\pm$0.022 & 0.370$\\pm$0.023',
'CW Gaussian':'CW Gaussian & 0.979$\\pm$0.002 & 0.908$\\pm$0.009 & 0.649$\\pm$0.008 & 0.458$\\pm$0.015',
'CW Mexican Hat':'CW Mexican Hat & 0.976$\\pm$0.004 & 0.911$\\pm$0.016 & 0.634$\\pm$0.016 & 0.513$\\pm$0.016'}
for m,prefix in rows.items():
    suffix=fmt(m,bold=(m==top))
    s=s.replace(prefix+'\\\\',prefix+' & '+suffix+'\\\\')
# HSI paragraph + figure replacement
insert=(f'\\paragraph{{Independent Pavia University HSI result.}}\n'
        f'Using the predeclared spatially disjoint protocol, Pavia University yields balanced accuracy {vr:.3f} for vector RBF and {cwmh:.3f} for CW-Mexican Hat. The strongest tested method is {top} at {topv:.3f}. The paired repeat-level CW-Mexican-Hat difference relative to vector RBF is {float(e_cw.mean_difference_vs_vector_rbf):+.3f} with a 95\\% repeat-level interval [{float(e_cw.ci95_low):+.3f}, {float(e_cw.ci95_high):+.3f}]. These results are reported as an independent-scene stress test rather than as cross-scene transfer, because every model is trained and evaluated within its own scene. Together with Indian Pines, the Pavia experiment broadens the HSI evidence from an AVIRIS agricultural scene to a ROSIS urban scene under the same leakage-controlled design principles.\n\n')
marker='\\begin{figure}[H]\n\\centering\n\\includegraphics[width=.88\\linewidth]{fig_hsi_indian_pines_v10.pdf}\n\\caption{Indian Pines balanced accuracy under spatially disjoint grouped nested validation with a guard-band purge. Error bars show standard deviation across repeat-level outer summaries.}\n\\label{fig:hsi-v8}\n\\end{figure}'
newfig=insert+'\\begin{figure}[H]\n\\centering\n\\includegraphics[width=.90\\linewidth]{fig_v11_two_hsi_scenes.pdf}\n\\caption{Balanced accuracy on Indian Pines and Pavia University under spatially disjoint grouped nested validation with guard-band purging. Error bars show standard deviation across repeat-level outer summaries.}\n\\label{fig:hsi-v11}\n\\end{figure}'
rep(marker,newfig,1)
# Discussion / limitations / conclusion / availability
s=s.replace('Indian Pines provides a complementary stress test:', 'The two HSI scenes provide complementary stress tests: Indian Pines shows that')
s=s.replace('Thus the HSI experiment supports competitive core-sensitive modeling under strict spatial separation. The mixed ranking is scientifically informative and motivates representation selection based on where discriminative information resides.',
            f'Pavia University adds an independent ROSIS urban scene, where CW-Mexican Hat reaches {cwmh:.3f} balanced accuracy and the top tested method ({top}) reaches {topv:.3f}. The two-scene evidence supports evaluating core-sensitive modeling under strict spatial separation without relying on one sensor or land-cover context. The mixed rankings remain scientifically informative and motivate representation selection based on where discriminative information resides.')
s=s.replace('Indian Pines remains a single HSI scene, rare classes are excluded by a predeclared sample/group sufficiency rule, and deterministic spectral binning trades spectral resolution for tractable nested comparison. Spatial grouping and guard-band purging reduce local leakage but do not establish cross-scene or cross-sensor generalization, while the Stereo task remains a reproducible patch-level proxy rather than a standalone application benchmark.',
            'The real-data suite now contains two independent HSI scenes, but this is not a cross-scene transfer study: every model is trained and evaluated within its own scene. The predeclared sample/group sufficiency rule and deterministic spectral binning trade coverage and spectral resolution for tractable leakage-controlled nested comparison. Spatial grouping and guard-band purging reduce local leakage but do not by themselves establish transfer to unseen sensors or geographic regions, while the Stereo task remains a reproducible patch-level proxy rather than a standalone application benchmark.')
s=s.replace('including spatially disjoint hyperspectral validation, CP/DuSK and a samplewise TT/K-STTM comparison,',
            'including spatially disjoint validation on two independent hyperspectral scenes, CP/DuSK and a samplewise TT/K-STTM comparison,')
s=s.replace('Indian Pines is publicly available from the UPV/EHU hyperspectral scene repository~\\cite{ehuhsi}.',
            'Indian Pines and Pavia University are publicly available from the UPV/EHU hyperspectral scene repository~\\cite{ehuhsi}.')
s=s.replace('The package additionally contains the Stereo third-order CRFF diagnostic, Indian Pines guard-band sensitivity/failure audits,',
            'The package additionally contains the Stereo third-order CRFF diagnostic, Indian Pines guard-band sensitivity/failure audits, the complete Pavia University split/class/model-selection audit,')
# repository ref broaden
s=s.replace('\\bibitem{ehuhsi} Gra\\~na M, Veganzones MA, Ayerdi B. Hyperspectral Remote Sensing Scenes: Indian Pines. Grupo de Inteligencia Computacional, University of the Basque Country (UPV/EHU). Public dataset repository; accessed 2026.',
            '\\bibitem{ehuhsi} Gra\\~na M, Veganzones MA, Ayerdi B. Hyperspectral Remote Sensing Scenes: Indian Pines and Pavia University. Grupo de Inteligencia Computacional, University of the Basque Country (UPV/EHU). Public dataset repository; accessed 2026.')
out.write_text(s,encoding='utf-8')
print('wrote',out)
