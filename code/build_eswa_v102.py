from pathlib import Path
import re
ROOT=Path(__file__).resolve().parents[1]
src=ROOT/'BSPC-D-26-09325_ESWA_v10_1.tex'
out=ROOT/'BSPC-D-26-09325_ESWA_v10_2.tex'
s=src.read_text(encoding='utf-8')

def rep(old,new,count=None):
    global s
    n=s.count(old)
    if n==0: raise RuntimeError('missing replacement anchor: '+old[:100])
    if count is not None and n!=count: raise RuntimeError(f'anchor count {n} != {count}: {old[:80]}')
    s=s.replace(old,new)

rep(r'\title{Core-Weighted Tucker Kernel Learning for Efficient Tensor Classification:\\ Exact Contractions, Random Features, and Core--Subspace Analysis}',
    r'\title{Core-Weighted Tucker Kernels for Scalable Tensor Classification:\\ Positive-Semidefinite Construction, Exact Contractions, and Random Features}',1)

# Abstract: tighter editor-facing summary, now reflecting v10.2 diagnostics.
abstract_repl=r'''\begin{abstract}
We introduce a core-weighted Tucker kernel for tensor classification in which each signed Tucker-core coefficient weights one tensor product of mode-wise kernel features. The resulting construction is positive semidefinite, reduces under linear base kernels to the Frobenius inner product of truncated Tucker reconstructions, and admits unit-diagonal normalization with the corresponding normalized-Frobenius interpretation. Exact tensor contractions replace literal dense-core pair enumeration, reducing the post-kernel cost from $O(r^{2N})$ to $O(Nr^{N+1})$ for equal multilinear rank $r$. A mode-coupled random Fourier map provides a scalable approximation with pairwise concentration and a finite-sample uniform Gram-matrix bound. Nested validation compares vector RBF, Tucker-linear, WSEK, DuSK, a samplewise K-STTM variant, and core-weighted kernels on four reproducible real-data tasks. On naturally third-order stereo RGB tensors, several structured kernels outperform flattening. On spatially disjoint Indian Pines, core-weighted Mexican Hat nearly matches vector RBF (balanced accuracy 0.513 versus 0.519) while exceeding the tested Tucker/CP/TT baselines. A guard-band sensitivity analysis shows that both leading HSI methods degrade under stricter spatial exclusion and that a 9-pixel guard is infeasible under the fixed class-complete nested protocol. Across 20 independent synthetic generators, core weighting is stronger for core-shift signals, whereas WSEK is stronger for factor-shift signals. Third-order random-feature tests show monotone Gram-error reduction as feature dimension grows, while classification convergence remains dataset-dependent; end-to-end timing reaches a 6.4$\times$ speedup at $n=300$. The framework is therefore a mathematically explicit and auditable tensor-kernel component rather than a claim of universal predictive superiority.
\end{abstract}'''
s=re.sub(r'\\begin\{abstract\}.*?\\end\{abstract\}',lambda m: abstract_repl,s,flags=re.S)

old_intro=r"""This work focuses on the \emph{full signed Tucker core}. We ask whether dense-core coefficients can enter a nonlinear tensor kernel explicitly, each exactly once, while preserving positive semidefiniteness and avoiding a literal double sum over all core-index pairs. The resulting feature map provides a direct linear-consistency identity and admits an exact contraction implementation. We then examine a second question that is important in practice: when does core-explicit modeling help relative to factor/subspace representations? This motivates mechanism-controlled experiments and a simple validation-selected convex combination of the proposed kernel and WSEK as a diagnostic for mixed core/subspace information. The convex combination is not presented as a new multiple-kernel-learning principle; its role is to test whether complementary inductive biases can be exploited without post-hoc test-set selection."""
new_intro=r"""This work focuses on the \emph{full signed Tucker core}. We ask whether dense-core coefficients can enter a nonlinear tensor kernel explicitly, each exactly once, while preserving positive semidefiniteness and avoiding a literal double sum over all core-index pairs. The resulting feature map provides a direct linear-consistency identity and admits an exact contraction implementation. We then examine a second question that is important in practice: when does core-explicit modeling help relative to factor/subspace representations? Mechanism-controlled generators, naturally third-order RGB tensors, and spatially disjoint hyperspectral validation are used to separate these inductive-bias regimes without post-hoc test-set selection."""
rep(old_intro,new_intro,1)

rep("An earlier version of the present authors' work was also posted at SSRN under abstract ID 7170610~\\cite{wangyang2026ssrn}. The initial SSRN formulation placed each Tucker-core coefficient inside every mode-wise base-kernel input. The current paper replaces that mathematical object rather than merely retuning it; \\cref{rem:preprint-difference} gives an explicit algebraic distinction.",
    "A preliminary version of the present authors' work was posted at SSRN under abstract ID 7170610~\\cite{wangyang2026ssrn} and was made inactive by the authors before this journal submission. The initial SSRN formulation placed each Tucker-core coefficient inside every mode-wise base-kernel input. The current paper replaces that mathematical object rather than merely retuning it; \\cref{rem:preprint-difference} gives an explicit algebraic distinction. The inactive record is retained here only for transparent provenance.",1)
rep("The detailed provenance comparison among the 2022 thesis, the initial SSRN posting, and the present formulation is provided in the Supplementary Material; the main text retains only the algebraic distinction needed to define the current contribution.",
    "The detailed provenance comparison among the 2022 thesis, the now-inactive initial SSRN posting, and the present formulation is provided in the Supplementary Material; the main text retains only the algebraic distinction needed to define the current contribution.",1)
rep("  \\item \\textbf{Broader empirical stress testing.} We evaluate vector, Tucker, CP/DuSK, core-weighted, and validation-selected fusion models on four real-data tasks, including a spatially disjoint hyperspectral benchmark, 20 independent synthetic generators, a multiclass stress test, and end-to-end timing that includes HOSVD preprocessing.",
    "  \\item \\textbf{Broader empirical stress testing.} We evaluate vector, Tucker, CP/DuSK, TT/K-STTM, and core-weighted models on four real-data tasks, including a spatially disjoint hyperspectral benchmark with guard-band sensitivity, 20 independent synthetic generators, a multiclass stress test, third-order random-feature diagnostics, and end-to-end timing that includes HOSVD preprocessing.",1)

# Uniform Gram bound after Proposition 3 proof.
anchor=r'''\end{proof}

For the Gaussian kernel, $\omega\sim\mathcal N(0,a^{-2}I)$.'''
insert=r'''\end{proof}

\begin{corollary}[Uniform finite-sample Gram approximation]
For a fixed sample $\{\mathcal X_i\}_{i=1}^{n}$, let
$B_{\max}=\max_{i,j}2^N\|\mathcal G_i\|_1\|\mathcal G_j\|_1$.
For the unnormalized random-feature estimator built from one shared set of random features,
\begin{equation}
\Pr\!\left(\max_{1\le i,j\le n}\left|z_D(\mathcal X_i)^\top z_D(\mathcal X_j)-K_{\CW}(\mathcal X_i,\mathcal X_j)\right|\ge\varepsilon\right)
\le 2n^2\exp\!\left(-\frac{D\varepsilon^2}{2B_{\max}^2}\right).
\label{eq:uniformgram}
\end{equation}
Consequently, probability at least $1-\delta$ is guaranteed whenever
$D\ge (2B_{\max}^2/\varepsilon^2)\log(2n^2/\delta)$.
\end{corollary}
\begin{proof}
Apply \cref{eq:crffbound} to each ordered sample pair and use the union bound. Pairwise errors need not be independent for this argument.
\end{proof}

For the Gaussian kernel, $\omega\sim\mathcal N(0,a^{-2}I)$.'''
rep(anchor,insert,1)

# Leakage and methods: fusion is now supplementary only.
rep("All choices that depend on comparisons across samples---Tucker/CP rank, kernel scale, WSEK exponent, SVM penalty, and fusion weight---are selected only from the corresponding outer-training partition.",
    "All choices that depend on comparisons across samples---Tucker/CP/TT rank, kernel scale, WSEK exponent, and SVM penalty---are selected only from the corresponding outer-training partition.",1)
rep("We do not reproduce that joint alignment procedure here, so the method is labeled ``K-STTM (samplewise) throughout. Both Prod and Sum constructions are candidates selected only by inner CV.",
    "We do not reproduce that joint alignment procedure here, so the method is labeled ``K-STTM (samplewise)'' throughout. Both Prod and Sum constructions are candidates selected only by inner CV.",1)
s=re.sub(r'\nA validation-selected convex combination\n\\begin\{equation\}.*?without looking at outer test data\.\n','\n',s,flags=re.S)

# Main table / figures: remove fusion and focus comparisons.
s=s.replace("Adaptive CW--WSEK & 0.985$\\pm$0.002 & 0.941$\\pm$0.011 & 0.690$\\pm$0.023 & --\\\\\n","")
s=s.replace('fig_v10_realdata_balacc.pdf','fig_v102_realdata_balacc.pdf')
# Guard-band sensitivity appended to HSI paragraph.
hsi_tail="""The HSI result is therefore interpreted together with the synthetic mechanism analysis rather than used to claim universal superiority of the proposed kernel. In particular, the benchmark tests whether explicit dense-core interactions remain useful after local train--test spatial correlation is actively suppressed."""
hsi_new=hsi_tail+r""" A predeclared guard-band sensitivity check using the same 412 patches and the same nested tuning grids further tests this choice. With a 3-pixel guard, balanced accuracy is $0.580\pm0.011$ for vector RBF and $0.553\pm0.018$ for CW-Mexican Hat; with the stricter 6-pixel guard used for the primary analysis, the values fall to $0.519\pm0.022$ and $0.513\pm0.016$, respectively. The mean eligible outer-training size drops from 266.9 to 217.6 patches. At 9 pixels, outer folds can be formed, but the fixed class-complete three-fold inner protocol becomes infeasible after the guard purge. Thus the 6-pixel setting is a stringent feasible design rather than a value selected to maximize accuracy; full split and failure audits are provided in the Supplementary Material."""
rep(hsi_tail,hsi_new,1)

# Synthetic fusion is supplementary only.
s=s.replace("Equal fusion (0.5/0.5) & 0.781$\\pm$0.070 & \\textbf{0.959$\\pm$0.036}\\\\\n","")
s=s.replace('fig_v6_synthetic_robustness.pdf','fig_v102_synthetic_robustness.pdf')
rep("The core-shift result is stable in direction: the core-weighted Mexican Hat kernel improves mean balanced accuracy by approximately 20.4 percentage points over WSEK. Under factor shift, the ordering reverses, with WSEK exceeding the core-weighted kernel by approximately 4.6 points. Equal fusion has the smallest gap between scenarios and performs best in the factor-shift setting, illustrating why data-adaptive combination can be useful when the information location is uncertain. The large between-generator standard deviation of the core-weighted method under factor shift also cautions against interpreting any single synthetic seed as definitive evidence.",
    "The core-shift result is stable in direction: the core-weighted Mexican Hat kernel improves mean balanced accuracy by approximately 20.4 percentage points over WSEK. Under factor shift, the ordering reverses, with WSEK exceeding the core-weighted kernel by approximately 4.6 points. The large between-generator standard deviation of the core-weighted method under factor shift also cautions against interpreting any single synthetic seed as definitive evidence. A simple CW--WSEK fusion diagnostic is retained in the Supplementary Material only; it is not part of the principal method comparison.",1)

# Add genuine third-order CRFF diagnostic.
crff_tail="""The memory comparison exposes an important practical nuance: for $n=200$, a dense exact Gram matrix is still compact, so CRFF is not automatically more memory efficient at large $D$. Its main advantage emerges as $n$ grows because exact storage scales as $O(n^2)$ whereas explicit features scale as $O(nD)$. The empirical accuracy curve shows that $D$ can be chosen to trade approximation quality against explicit-feature cost rather than being treated as a universally superior replacement."""
crff_new=crff_tail+"""

To verify that the approximation behavior is not specific to second-order matrices, we repeated the fixed-setting diagnostic on the naturally third-order Stereo RGB tensors using rank $(3,3,2)$, $a=1$, and the same spatial groups. The exact CW-Mexican-Hat kernel reaches balanced accuracy 0.652. As $D$ increases from 128 to 4096, the mean relative Gram error decreases monotonically from 0.282 to 0.048; balanced accuracy is 0.602 at $D=128$, 0.616 at $D=1024$, 0.622 at $D=2048$, and 0.628 at $D=4096$. Thus the kernel approximation itself converges cleanly in a genuine third-order setting, while the classifier remains measurably below the exact fixed-setting result at the tested dimensions. This negative gap is reported deliberately and cautions against extrapolating the near-exact LFW classification behavior to every tensor task. Complete accuracy, AUC, time, memory, and random-seed variability are reported in the Supplementary Material."""
rep(crff_tail,crff_new,1)

# Discussion: remove fusion paragraph and strengthen CRFF/guard interpretation.
s=re.sub(r'\nThird, the adaptive CW--WSEK combination should be interpreted conservatively\..*?therefore should not be oversold\.\n','\n',s,flags=re.S)
s=s.replace("Fourth, the random-feature study now connects", "Third, the random-feature study now connects")
s=s.replace("This makes the exact and approximate implementations complementary rather than competing alternatives.",
            "The new third-order Stereo diagnostic additionally shows monotone Gram-error reduction but slower classification convergence than on LFW, so the exact and approximate implementations are complementary rather than competing alternatives.",1)
# SSRN discussion status.
rep("The initial SSRN posting by the present authors used the different kernel in \\cref{eq:preliminarykernel}. Because the present kernel, validity argument, deterministic representation, computational route, validation design, and evidence base have all changed, the historical ADNI accuracies are intentionally excluded.",
    "The initial SSRN posting by the present authors used the different kernel in \\cref{eq:preliminarykernel}; the authors made that preliminary record inactive before this journal submission. Because the present kernel, validity argument, deterministic representation, computational route, validation design, and evidence base have all changed, the historical ADNI accuracies are intentionally excluded.",1)
# Limitations includes new protocol audit.
s=s.replace("Spatial grouping and guard-band purging reduce local leakage but cannot establish cross-scene or cross-sensor generalization.",
            "Spatial grouping and guard-band purging reduce local leakage but cannot establish cross-scene or cross-sensor generalization. Guard-band sensitivity now shows that the primary 6-pixel result is stricter than a 3-pixel alternative and that 9 pixels is infeasible under the unchanged class-complete nested protocol, but this remains a within-scene sensitivity analysis rather than external validation.",1)
# Conclusion no fusion claim.
s=s.replace("factor/subspace methods remain preferable on some problems, and training-only fusion can provide a practical robustness mechanism when the information location is uncertain. The computational results further show",
            "factor/subspace methods remain preferable on some problems. The computational results further show",1)
# Data/code adds v10.2 outputs.
s=s.replace("The package additionally contains deterministic-HOSVD tied-subspace and samplewise K-STTM regression tests:",
            "The package additionally contains the Stereo third-order CRFF diagnostic, Indian Pines guard-band sensitivity/failure audits, and deterministic-HOSVD tied-subspace and samplewise K-STTM regression tests:",1)
# Reference status.
rep(r'\bibitem{wangyang2026ssrn} Wang Y, Yang S. SSRN abstract 7170610. Initial posting 29 July 2026; revised preprint record, 2026. doi:10.2139/ssrn.7170610.',
    r'\bibitem{wangyang2026ssrn} Wang Y, Yang S. SSRN abstract 7170610. Preliminary posting 29 July 2026; made inactive by the authors before journal submission, 30 August 2026. doi:10.2139/ssrn.7170610.',1)

out.write_text(s,encoding='utf-8')
print('wrote',out)
# sanity checks
for bad in ['validation-selected fusion models','Adaptive CW--WSEK &','revised preprint record','labeled ``K-STTM (samplewise) throughout']:
    print(bad, bad in s)
abs_=re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}',s,re.S).group(1)
print('abstract words',len(re.findall(r"[A-Za-z0-9]+(?:[-][A-Za-z0-9]+)*",abs_)))
