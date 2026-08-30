#!/usr/bin/env python3
from pathlib import Path
import re
ROOT=Path(__file__).resolve().parents[1]
src=ROOT/'BSPC-D-26-09325_ESWA_v11.tex'
out=ROOT/'BSPC-D-26-09325_ESWA_v12.tex'
s=src.read_text()

old_abs=re.search(r'\\begin\{abstract\}\n(.*?)\n\\end\{abstract\}',s,re.S).group(1)
new_abs=("We introduce a core-weighted Tucker kernel for structured tensor classification in which each signed Tucker-core coefficient weights one tensor product of mode-wise kernel features. An explicit Hilbert-space construction establishes positive semidefiniteness; with linear base kernels, the kernel recovers the Frobenius inner product of truncated Tucker reconstructions and admits the corresponding normalized-Frobenius form. Exact tensor contractions reduce post-kernel evaluation from $O(r^{2N})$ to $O(Nr^{N+1})$ for equal multilinear rank $r$, while mode-coupled random Fourier features provide pairwise and finite-sample uniform Gram-matrix guarantees. Nested validation compares vector, Tucker, CP, tensor-train, and core-weighted kernels on five reproducible real-data tasks, including two independently evaluated spatially disjoint hyperspectral scenes. On Indian Pines, core-weighted Mexican Hat reaches balanced accuracy 0.513 versus 0.519 for vector RBF; on the independent ROSIS Pavia University scene, CW Gaussian reaches 0.835 versus 0.834 for vector RBF. Across 20 generators, CW Mexican Hat exceeds WSEK under core shift (0.810 versus 0.606) but not factor shift (0.894 versus 0.940). A signed-core ablation further shows that replacing $g_{\\mathbf m}$ by $|g_{\\mathbf m}|$ lowers core-shift accuracy to 0.767 and a fixed Pavia diagnostic from 0.783 to 0.762, while magnitude-only weighting is favored under factor shift. Finally, a controlled third-order $n=250$--2000 stress test gives empirical end-to-end log--log slopes of 1.91 for exact evaluation and 0.97 for CRFF, with a 15.6$\\times$ speedup at $n=2000$. These results establish a valid, auditable, and scalable kernel component with a directly tested sign-sensitive inductive bias.")
s=s.replace(old_abs,new_abs)

s=s.replace(
"  \\item \\textbf{Broader empirical stress testing.} We evaluate vector, Tucker, CP/DuSK, TT/K-STTM, and core-weighted models on five real-data tasks, including two independently evaluated spatially disjoint hyperspectral scenes plus guard-band sensitivity on Indian Pines, 20 independent synthetic generators, a multiclass stress test, third-order random-feature diagnostics, and end-to-end timing that includes HOSVD preprocessing.",
"  \\item \\textbf{Mechanism and scale stress testing.} We evaluate vector, Tucker, CP/DuSK, TT/K-STTM, and core-weighted models on five real-data tasks, including two independently evaluated spatially disjoint hyperspectral scenes. A signed/magnitude/energy/uniform core-weight ablation directly tests the role of core signs, while third-order random-feature diagnostics and a controlled $n=250$--2000 stress test probe approximation and sample-size scaling."
)

old_mech=r'''\subsection{Mechanism robustness over 20 independent generators}
The synthetic generators from the earlier analysis are rerun with 20 independent random seeds. Each problem contains a core-shift condition, where class information is injected mainly through signed dense-core interactions, and a factor-shift condition, where the class difference is concentrated primarily in a mode subspace. For this robustness experiment, fixed diagnostic settings are used across generators so that variability reflects the data-generating mechanism rather than repeated hyperparameter search.

\begin{table}[H]
\centering
\caption{Balanced accuracy across 20 independent synthetic generators (mean $\pm$ standard deviation).}
\label{tab:v6synth}
\begin{tabular}{lcc}
\toprule
Method & Core-shift & Factor-shift\\
\midrule
WSEK & 0.606$\pm$0.057 & 0.940$\pm$0.042\\
CW Mexican Hat & \textbf{0.810$\pm$0.107} & 0.894$\pm$0.135\\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[H]
\centering
\includegraphics[width=.78\linewidth]{fig_v102_synthetic_robustness.pdf}
\caption{Mechanism robustness across 20 independent synthetic generators. Error bars are 95\% intervals across generator seeds.}
\label{fig:v6synth}
\end{figure}

The core-shift result is stable in direction: the core-weighted Mexican Hat kernel improves mean balanced accuracy by approximately 20.4 percentage points over WSEK. Under factor shift, the ordering reverses, with WSEK exceeding the core-weighted kernel by approximately 4.6 points. The large between-generator standard deviation of the core-weighted method under factor shift also cautions against interpreting any single synthetic seed as definitive evidence. A simple CW--WSEK fusion diagnostic is retained in the Supplementary Material only; it is not part of the principal method comparison.
'''
new_mech=r'''\subsection{Mechanism robustness and signed-core ablation}
The synthetic generators from the earlier analysis are rerun with 20 independent random seeds. Each problem contains a core-shift condition, where class information is injected mainly through signed dense-core interactions, and a factor-shift condition, where the class difference is concentrated primarily in a mode subspace. For this robustness experiment, fixed diagnostic settings are used across generators so that variability reflects the data-generating mechanism rather than repeated hyperparameter search.

\begin{table}[H]
\centering
\caption{Balanced accuracy across 20 independent synthetic generators (mean $\pm$ standard deviation).}
\label{tab:v6synth}
\begin{tabular}{lcc}
\toprule
Method & Core-shift & Factor-shift\\
\midrule
WSEK & 0.606$\pm$0.057 & 0.940$\pm$0.042\\
CW Mexican Hat & \textbf{0.810$\pm$0.107} & 0.894$\pm$0.135\\
\bottomrule
\end{tabular}
\end{table}

The core-shift result is stable in direction: the core-weighted Mexican Hat kernel improves mean balanced accuracy by approximately 20.4 percentage points over WSEK. Under factor shift, the ordering reverses, with WSEK exceeding the core-weighted kernel by approximately 4.6 points. This motivates a more direct ablation of the defining core weights.

\paragraph{Signed-core ablation.}
To isolate whether the \emph{sign} of the Tucker core matters, we replace the coefficient $g_{\mathbf m}$ in the feature map by four fixed transformations: $g_{\mathbf m}$ (Signed), $|g_{\mathbf m}|$ (Magnitude), $g_{\mathbf m}^2$ (Energy), or $1$ (Uniform). Every variant remains positive semidefinite because it is obtained by substituting a deterministic scalar weight into the same explicit feature map. The synthetic experiment uses the original fixed rank $(3,3,2)$, Mexican-Hat scale $a=1$, and $C=1$. For the two HSI scenes, a separate fixed-setting diagnostic uses rank $(3,3,5)$, $a=1$, $C=1$, the Mexican-Hat base kernel, and exactly the same spatially disjoint outer folds and 6-pixel guard purge as the principal analysis; these diagnostic values are not replacements for the nested-tuned results in \cref{tab:v6real}.

\begin{table}[H]
\centering
\caption{Core-weight ablation under fixed diagnostic settings (balanced accuracy, mean $\pm$ standard deviation).}
\label{tab:v12ablation}
\begin{tabular}{lcccc}
\toprule
Core weighting & Core shift & Factor shift & Indian Pines & Pavia University\\
\midrule
Signed $g_{\mathbf m}$ & \textbf{0.810$\pm$0.107} & 0.894$\pm$0.135 & 0.396$\pm$0.009 & \textbf{0.783$\pm$0.004}\\
Magnitude $|g_{\mathbf m}|$ & 0.767$\pm$0.067 & 0.991$\pm$0.011 & \textbf{0.397$\pm$0.009} & 0.762$\pm$0.009\\
Energy $g_{\mathbf m}^2$ & 0.776$\pm$0.072 & 0.976$\pm$0.025 & \textbf{0.397$\pm$0.009} & 0.759$\pm$0.004\\
Uniform $1$ & 0.660$\pm$0.073 & \textbf{0.994$\pm$0.010} & 0.383$\pm$0.007 & 0.657$\pm$0.010\\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[H]
\centering
\includegraphics[width=.92\linewidth]{fig_v12_core_weight_ablation.pdf}
\caption{Core-weight ablation. Synthetic results average 20 generators; HSI results use the fixed Mexican-Hat diagnostic described above. Error bars show standard deviation, not nested-tuned performance uncertainty.}
\label{fig:v12ablation}
\end{figure}

The ablation sharpens the inductive-bias interpretation. Under core shift, retaining signed coefficients improves mean balanced accuracy by 4.3 points relative to magnitude-only weighting and by 14.9 points relative to uniform weights. Under factor shift, however, magnitude, energy, and uniform weights all outperform the signed construction, showing that sign preservation is not a generic performance advantage. The real scenes are similarly non-uniform: Indian Pines shows essentially no Signed--Magnitude separation at the fixed diagnostic setting, whereas on Pavia University Signed exceeds Magnitude by 2.1 points and Energy by 2.3 points. Across the five Pavia repeats, the Magnitude-minus-Signed difference is $-0.021$ with a 95\% repeat-level interval $[-0.031,-0.011]$. The evidence therefore supports a specific claim: signed core patterns can carry discriminative information in core-sensitive regimes, rather than a claim that signed weighting should dominate every tensor task. A simple CW--WSEK fusion diagnostic is retained in the Supplementary Material only.
'''
if old_mech not in s:
    raise SystemExit('mechanism block not found')
s=s.replace(old_mech,new_mech)

old_runtime=r'''\subsection{End-to-end timing including HOSVD}
Unlike the earlier microbenchmarks, the present timing includes deterministic HOSVD preprocessing, kernel/feature construction, and classifier fitting. The naturally third-order stereo tensors are used with rank $(3,3,2)$. Times are medians of three runs.

\begin{table}[H]
\centering
\caption{End-to-end median runtime including HOSVD preprocessing. CRFF uses $D=256$.}
\label{tab:v6runtime}
\begin{tabular}{rrrr}
\toprule
$n$ & Exact pipeline (s) & CRFF-256 pipeline (s) & Speedup\\
\midrule
50  & 0.030 & 0.023 & 1.32$\times$\\
100 & 0.092 & 0.043 & 2.15$\times$\\
200 & 0.377 & 0.088 & 4.29$\times$\\
300 & 0.860 & 0.133 & 6.44$\times$\\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[H]
\centering
\includegraphics[width=.76\linewidth]{fig_v6_runtime_e2e.pdf}
\caption{End-to-end runtime including HOSVD preprocessing, representation construction, and classifier fitting.}
\label{fig:v6runtime}
\end{figure}

These timings complement the exact pairwise-contraction identity: the contraction removes the rank-related core-pair bottleneck, while CRFF addresses the sample-pair bottleneck. The observed speedup grows with $n$, which is consistent with replacing dense Gram construction by explicit $D$-dimensional features.
'''
new_runtime=r'''\subsection{End-to-end scalability including HOSVD}
The real Stereo benchmark already shows increasing speedup from 1.32$\times$ at $n=50$ to 6.44$\times$ at $n=300$ when deterministic HOSVD preprocessing, representation construction, and classifier fitting are all included. To test the sample-size regime more directly, we add a controlled third-order stress test with deterministic $10\times9\times8$ tensors, rank $(3,3,2)$, Mexican-Hat scale $a=1$, and CRFF dimension $D=256$. Data generation is excluded from timing; both pipelines receive the same tensors. Times below are medians of three runs.

\begin{table}[H]
\centering
\caption{Controlled large-$n$ end-to-end scaling. ``Storage'' is the principal exact Gram or CRFF feature array.}
\label{tab:v12runtime}
\begin{tabular}{rrrrrr}
\toprule
$n$ & Exact (s) & CRFF-256 (s) & Speedup & Exact storage (MB) & CRFF storage (MB)\\
\midrule
250  & 0.176 & 0.081 & 2.20$\times$ & 0.5 & 0.512\\
500  & 0.621 & 0.153 & 4.07$\times$ & 2.0 & 1.024\\
1000 & 2.338 & 0.303 & 7.66$\times$ & 8.0 & 2.048\\
2000 & 9.432 & 0.610 & 15.61$\times$ & 32.0 & 4.096\\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[H]
\centering
\includegraphics[width=.78\linewidth]{fig_v12_large_n_scaling.pdf}
\caption{Controlled large-$n$ end-to-end scaling on fixed third-order tensors. Both axes are logarithmic.}
\label{fig:v12runtime}
\end{figure}

A log--log fit over $n=250$--2000 gives an empirical slope of 2.03 for exact Gram construction and 0.99 for CRFF feature construction; the corresponding end-to-end slopes are 1.91 and 0.97. At $n=2000$, the exact Gram requires 32.0 MB while CRFF-256 uses 4.096 MB for the explicit feature array. These measurements do not replace asymptotic analysis or constitute a hardware-independent benchmark, but they make the two sample-size regimes visible at a scale where the $O(n^2)$ versus $O(nD)$ distinction is no longer masked by fixed preprocessing cost.
'''
if old_runtime not in s:
    raise SystemExit('runtime block not found')
s=s.replace(old_runtime,new_runtime)

s=s.replace(
"The expanded experiments sharpen the interpretation of the proposed method. First, the dense-core kernel is mathematically well defined and computationally tractable, but its predictive value depends on where discriminative information resides. The 20-generator study makes this point more convincingly than a single synthetic instance: explicit core weighting is strongly beneficial when class information is injected into signed core interactions, whereas WSEK is better when the primary shift is in the factors. This is an inductive-bias result, not a claim that one tensor representation dominates another.",
"The expanded experiments sharpen the interpretation of the proposed method. First, the dense-core kernel is mathematically well defined and computationally tractable, but its predictive value depends on where discriminative information resides. The 20-generator study shows that CW-Mexican-Hat is substantially stronger than WSEK when class information is injected into signed core interactions, whereas WSEK is better when the primary shift is in the factors. The new core-weight ablation goes one step further: Signed weighting is stronger than Magnitude/Energy under the core-shift mechanism and on the fixed Pavia diagnostic, but not on factor shift or Indian Pines. The defining contribution is therefore a sign-sensitive inductive bias, not a generic advantage of retaining signs in every dataset."
)
s=s.replace(
"Third, the random-feature study now connects approximation error to classification accuracy, memory, and end-to-end time. At moderate $n$, exact Gram storage can be smaller than a high-dimensional explicit feature matrix. At larger $n$, however, the different $O(n^2)$ versus $O(nD)$ scaling becomes increasingly relevant, and the measured end-to-end speedup grows from approximately 1.3$\\times$ at $n=50$ to 6.4$\\times$ at $n=300$. The new third-order Stereo diagnostic additionally shows monotone Gram-error reduction but slower classification convergence than on LFW, so the exact and approximate implementations are complementary rather than competing alternatives.",
"Third, the random-feature study connects approximation error to classification accuracy, storage, and end-to-end time. The third-order Stereo diagnostic shows monotone Gram-error reduction but slower classification convergence than on LFW. The controlled $n=250$--2000 stress test then exposes the sample-size crossover directly: empirical end-to-end slopes are 1.91 for exact evaluation and 0.97 for CRFF, and the speedup reaches 15.6$\\times$ at $n=2000$. Exact and approximate implementations are therefore complementary, with the latter becoming increasingly attractive when the sample-pair bottleneck dominates."
)
s=s.replace(
"Finally, the synthetic robustness study uses fixed diagnostic settings and therefore tests mechanism stability rather than end-to-end tuned performance.",
"Finally, the synthetic robustness and core-weight ablation use fixed diagnostic settings and therefore test mechanism sensitivity rather than end-to-end tuned performance. The $n=250$--2000 scaling study is a controlled implementation stress test on fixed synthetic tensors, not a claim about wall-clock performance on all hardware or applications."
)
s=s.replace(
"We developed and stress-tested a core-weighted Tucker kernel framework for structured classification. The construction is positive semidefinite, linearly consistent with truncated Tucker reconstruction, reproducible under a deterministic HOSVD convention, and evaluable either exactly by tensor contraction or approximately through mode-coupled random features. Expanded real-data experiments, including spatially disjoint validation on two independent hyperspectral scenes, CP/DuSK and a samplewise TT/K-STTM comparison, 20 independent mechanism generators, multiclass testing, and end-to-end timing clarify both strengths and limits. The method contributes a distinct sensitivity to signed dense-core interactions that complements factor/subspace representations. The computational results further show that exact contraction and random features address different scaling regimes. Taken together, the work provides a theoretically grounded, auditable, and practically testable tensor-kernel framework for intelligent classification systems, with empirical diagnostics that identify when core-explicit modeling is advantageous.",
"We developed and stress-tested a core-weighted Tucker kernel framework for structured classification. The construction is positive semidefinite, linearly consistent with truncated Tucker reconstruction, reproducible under a deterministic HOSVD convention, and evaluable either exactly by tensor contraction or approximately through mode-coupled random features. Expanded real-data experiments include spatially disjoint validation on two independent hyperspectral scenes, CP/DuSK and a samplewise TT/K-STTM comparison, multiclass testing, and third-order approximation diagnostics. A direct Signed/Magnitude/Energy/Uniform ablation demonstrates that the proposed signed weights encode a task-dependent sensitivity to core sign patterns rather than merely core magnitude, while the $n=250$--2000 stress test empirically separates near-quadratic exact evaluation from near-linear CRFF scaling. Taken together, the work provides a theoretically grounded, auditable, and practically testable tensor-kernel framework with explicit evidence for both its mechanism and its computational regime."
)
s=s.replace(
"The package additionally contains the Stereo third-order CRFF diagnostic, Indian Pines guard-band sensitivity/failure audits, the complete Pavia University split/class/model-selection audit, and deterministic-HOSVD tied-subspace and samplewise K-STTM regression tests:",
"The package additionally contains the Signed/Magnitude/Energy/Uniform core-weight ablation, the controlled $n=250$--2000 scaling stress test, the Stereo third-order CRFF diagnostic, Indian Pines guard-band sensitivity/failure audits, the complete Pavia University split/class/model-selection audit, and deterministic-HOSVD tied-subspace and samplewise K-STTM regression tests:"
)

# Version marker in source comments is unnecessary; just write v12.
out.write_text(s)
print(out)
