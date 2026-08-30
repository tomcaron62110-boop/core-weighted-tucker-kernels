from pathlib import Path
import re, json
ROOT=Path(__file__).resolve().parents[1]
src=ROOT/'BSPC-D-26-09325_ESWA_v9.tex'
out=ROOT/'BSPC-D-26-09325_ESWA_v10.tex'
s=src.read_text()

abstract=r'''\begin{abstract}
We introduce a core-weighted Tucker kernel for tensor classification in which each signed Tucker-core coefficient weights one tensor product of mode-wise kernel features. The construction is positive semidefinite, reduces under linear base kernels to the Frobenius inner product of truncated Tucker reconstructions, and admits unit-diagonal normalization with a corresponding normalized-Frobenius interpretation. A sequence of exact tensor contractions replaces literal dense-core pair enumeration, reducing the post-kernel cost from $O(r^{2N})$ to $O(Nr^{N+1})$ for equal multilinear rank $r$, while a mode-coupled random Fourier map provides a scalable approximation. We evaluate vector RBF, Tucker-linear, WSEK, DuSK, K-STTM, and core-weighted kernels using nested validation on four reproducible real-data tasks. On naturally third-order stereo RGB tensors, several structured kernels improve substantially over flattening; on spatially disjoint Indian Pines, core-weighted Mexican Hat nearly matches vector RBF (balanced accuracy 0.513 versus 0.519) and exceeds the other tested Tucker/CP/TT baselines. Across 20 independent synthetic generators, core-weighted Mexican Hat is stronger than WSEK for core-shift signals (0.810 versus 0.606), whereas WSEK is stronger for factor-shift signals (0.940 versus 0.894), exposing complementary inductive biases. The random-feature approximation matches the exact classifier closely at moderate feature dimension, and end-to-end HOSVD-to-classifier timing reaches a 6.4$\times$ speedup at $n=300$. The resulting framework is a mathematically explicit, auditable, and scalable tensor-kernel component rather than a claim of universal predictive superiority.
\end{abstract}'''
s=re.sub(r'\\begin\{abstract\}.*?\\end\{abstract\}',lambda m: abstract,s,flags=re.S)

# Contemporary positioning in introduction.
s=s.replace(
"Recent STM research has also explored low-rank multiclass models, tensor-ring kernels, and fully connected tensor-network machines with screening acceleration~\\cite{yang2025lrstm,li2026strkm,wang2026fctn}.",
"Recent STM research has also explored low-rank multiclass models, safe screening, imbalanced tensor learning, margin-distribution objectives, tensor-ring kernels, and fully connected tensor-network machines~\\cite{yang2025lrstm,li2025screening,liu2026sslm,xu2025spmdlrt,li2026strkm,wang2026fctn}."
)

# Remove defensive prior-art table from main text; provenance remains in Supplement.
s=re.sub(r'\n\\subsection\*\{Relationship to prior Tucker--wavelet work\}.*?\\end\{table\}\n',lambda m: "\nThe detailed provenance comparison among the 2022 thesis, the initial SSRN posting, and the present formulation is provided in the Supplementary Material; the main text retains only the algebraic distinction needed to define the current contribution.\n",s,flags=re.S)

# Multiclass implementation clarification after binary STM viewpoint.
needle="This is the kernelized STM viewpoint used here; the contribution concerns the tensor kernel rather than a new quadratic-program solver."
rep=needle+" For multiclass experiments, the same positive-semidefinite precomputed Gram matrix is passed to the standard libsvm one-versus-one multiclass SVC; the reported one-versus-rest score layout is used only to compute classwise AUC. No novelty is claimed for the multiclass decomposition itself."
s=s.replace(needle,rep)

# HOSVD invariance regression note.
needle2="This extends the sign convention used in WSEK~\\cite{kour2023wsek} to numerically tied subspaces."
rep2=needle2+" A numerical invariance regression reported in the Supplementary Material rotates an exactly tied two-dimensional subspace before canonicalization and recovers the same canonical basis to $2.2\\times10^{-16}$ maximum absolute difference."
s=s.replace(needle2,rep2)

# Normalized linear consistency clarification.
linblock=r'''\begin{corollary}[Normalized linear consistency]
Under the assumptions of Corollary~2 and positive self-inner-products, the unit-diagonal kernel in \cref{eq:normalized} equals the cosine similarity between the two truncated Tucker reconstructions,
\begin{equation}
\overline K_{\CW}(\mathcal X,\mathcal Y)=
\frac{\langle \widehat{\mathcal X},\widehat{\mathcal Y}\rangle_{\F}}
{\|\widehat{\mathcal X}\|_{\F}\,\|\widehat{\mathcal Y}\|_{\F}}.
\end{equation}
Thus the unnormalized linear identity is a Frobenius inner product, whereas the normalized experimental kernel has the corresponding normalized-Frobenius interpretation.
\end{corollary}
'''
marker="which is the Frobenius inner product obtained by expanding the two Tucker reconstructions into rank-one terms.\n\\end{proof}"
s=s.replace(marker,marker+"\n"+linblock)

# Compared methods: add K-STTM implementation details.
old="We compare vector RBF SVM, Tucker-linear, WSEK~\\cite{kour2023wsek}, DuSK~\\cite{he2014}, core-weighted Gaussian, and core-weighted Mexican Hat kernels."
new="We compare vector RBF SVM, Tucker-linear, WSEK~\\cite{kour2023wsek}, DuSK~\\cite{he2014}, K-STTM~\\cite{chen2022ksttm}, core-weighted Gaussian, and core-weighted Mexican Hat kernels. For K-STTM we use the samplewise TT-SVD option explicitly discussed by Chen et al., with a common prescribed rank across samples and deterministic SVD sign fixing; both K-STTM-Prod and K-STTM-Sum are candidates selected only by inner CV."
s=s.replace(old,new)
old2="The SVM penalty is selected from $C\\in\\{0.1,1,10\\}$. Gaussian/Mexican-Hat scales use $a\\in\\{0.5,1,2\\}$; WSEK searches $g\\in\\{0.5,1,2\\}$ together with $p\\in\\{0,1/N,1\\}$; DuSK searches CP rank $R\\in\\{2,3\\}$ and $g\\in\\{0.5,1,2\\}$. Every choice is made using only the inner training folds."
new2="The SVM penalty is selected from $C\\in\\{0.1,1,10\\}$. Gaussian/Mexican-Hat scales use $a\\in\\{0.5,1,2\\}$; WSEK searches $g\\in\\{0.5,1,2\\}$ together with $p\\in\\{0,1/N,1\\}$; DuSK searches CP rank $R\\in\\{2,3\\}$ and $g\\in\\{0.5,1,2\\}$. K-STTM searches TT rank $2,3,4$ for matrices and $(2,2),(3,3)$ for third-order tensors, Gaussian scale $\\sigma\\in\\{0.5,1,2\\}$, and the Prod/Sum construction. Every choice is made using only the inner training folds."
s=s.replace(old2,new2)

# Insert K-STTM results row.
s=s.replace("DuSK & 0.989$\\pm$0.003 & 0.956$\\pm$0.008 & \\textbf{0.706$\\pm$0.031} & 0.447$\\pm$0.024\\\\\n",
"DuSK & 0.989$\\pm$0.003 & 0.956$\\pm$0.008 & \\textbf{0.706$\\pm$0.031} & 0.447$\\pm$0.024\\\\\nK-STTM & 0.982$\\pm$0.004 & 0.941$\\pm$0.010 & 0.683$\\pm$0.022 & 0.370$\\pm$0.023\\\\\n")

s=s.replace('fig_v6_realdata_balacc.pdf','fig_v10_realdata_balacc.pdf')
s=s.replace('fig_hsi_indian_pines_v8.pdf','fig_hsi_indian_pines_v10.pdf')

# Expand stereo interpretation with K-STTM effect.
s=s.replace(
"Paired across the five outer-CV repeats, the stereo balanced-accuracy differences relative to vector RBF are $+0.104$ for DuSK (95\\% repeat-level interval $[0.074,0.135]$), $+0.090$ for WSEK ($[0.052,0.127]$), and $+0.048$ for core-weighted Gaussian ($[0.018,0.078]$).",
"Paired across the five outer-CV repeats, the stereo balanced-accuracy differences relative to vector RBF are $+0.104$ for DuSK (95\\% repeat-level interval $[0.074,0.135]$), $+0.090$ for WSEK ($[0.052,0.127]$), $+0.082$ for K-STTM ($[0.029,0.135]$), and $+0.048$ for core-weighted Gaussian ($[0.018,0.078]$)."
)

# HSI interpretation includes K-STTM negative result.
s=s.replace(
"In contrast, CW-Mexican Hat remains above WSEK (0.441), DuSK (0.447), and Tucker-linear (0.405) under the same spatially disjoint protocol.",
"In contrast, CW-Mexican Hat remains above WSEK (0.441), DuSK (0.447), Tucker-linear (0.405), and K-STTM (0.370) under the same spatially disjoint protocol. The K-STTM deficit relative to vector RBF is $-0.149$ with repeat-level interval $[-0.201,-0.097]$, providing a useful negative control: a strong TT-kernel baseline that helps on Stereo does not automatically transfer to this spatial--spectral setting."
)

# Discussion references K-STTM behavior.
s=s.replace(
"DuSK and WSEK are strongest there, while the core-weighted family also improves over vector RBF.",
"DuSK and WSEK are strongest there, K-STTM also improves materially over vector RBF, and the core-weighted family remains competitive."
)
s=s.replace(
"whereas WSEK, DuSK, and Tucker-linear are lower under the same protocol.",
"whereas WSEK, DuSK, K-STTM, and Tucker-linear are lower under the same protocol."
)

# Replace outdated K-STTM limitation with current contemporary-baseline limitation.
oldlim="DuSK is included, but a full K-STTM reproduction was not added because the original K-STTM design uses a training-fold-dependent stacked TT decomposition; its authors provide an open MATLAB/Octave implementation, but a faithful nested-CV port would require rebuilding the representation inside every inner split. We therefore prefer an explicit limitation to a simplified surrogate that could introduce leakage or alter the published method."
newlim="A strong TT-kernel baseline is now included through the samplewise K-STTM option described in the original paper, with Prod/Sum and TT rank selected inside nested validation. Newer STRKM and FCTN-STM models are cited for contemporary context but are not benchmarked directly because they introduce different tensor-network parameterizations and optimization/screening pipelines rather than a drop-in fixed Gram construction; a faithful comparison would require a separate solver-level reproduction rather than a surrogate kernel."
s=s.replace(oldlim,newlim)

# Conclusion mentions TT baseline.
s=s.replace("including spatially disjoint hyperspectral validation, a CP/DuSK baseline, 20 independent mechanism generators",
            "including spatially disjoint hyperspectral validation, CP/DuSK and TT/K-STTM baselines, 20 independent mechanism generators")

# Reproducibility + AI verification chain.
s=s.replace(
"Synthetic data are generated from documented random seeds by the supplied code.",
"Synthetic data are generated from documented random seeds by the supplied code. The package additionally contains deterministic-HOSVD tied-subspace and K-STTM regression tests: the tied-basis rotation test agrees to $2.2\\times10^{-16}$ maximum absolute difference, full-rank TT reconstruction errors are below $8\\times10^{-16}$, and the linear K-STTM-Prod identity agrees with the tensor Frobenius inner product to approximately $10^{-14}$ absolute error. All AI-assisted code drafts were manually reviewed and were accepted only after analytic-identity tests, fixed-seed reruns, and result-table consistency checks; AI was not used to select, suppress, or alter experimental outcomes."
)

s=s.replace(
"During the preparation of this work, the authors used ChatGPT (OpenAI) to assist with language editing, manuscript organization, consistency checking, and experimental-code drafting. The authors reviewed, verified, and edited the resulting content and take full responsibility for the manuscript and reported results.",
"During the preparation of this work, the authors used ChatGPT (OpenAI) to assist with language editing, manuscript organization, consistency checking, and experimental-code drafting. All AI-assisted code was manually reviewed and validated against analytic identities, numerical regression tests, and fixed-seed reruns; AI was not used for outcome selection or data manipulation. The authors reviewed, verified, and edited the resulting content and take full responsibility for the manuscript and reported results."
)

# Add recent references before wavelet refs.
anchor="\\bibitem{wang2026fctn} Wang H, Jiang K, Li X, He H, Xu Y. Support fully-connected tensor networks machine and its safe screening rule. \\emph{Expert Systems with Applications}. 2026;317:131865. doi:10.1016/j.eswa.2026.131865.\n"
extra=r'''
\bibitem{li2025screening} Li X, Wang H, Xu Y. Safe and accelerated screening framework for support tensor machines. \emph{Neural Networks}. 2025;188:107458. doi:10.1016/j.neunet.2025.107458.

\bibitem{liu2026sslm} Liu H, Li X, Xu Y. Small sphere and large margin support tensor machines for imbalanced tensor data classification. \emph{Neural Networks}. 2026;194:108158. doi:10.1016/j.neunet.2025.108158.

\bibitem{xu2025spmdlrt} Xu Y, Li J, Hua C, Yang Y. Structure-preserving margin distribution learning for high-order tensor data with low-rank decomposition. \emph{arXiv preprint} arXiv:2509.14577; 2025.
'''
s=s.replace(anchor,anchor+extra)

out.write_text(s)
print('wrote',out)
# abstract word count rough
m=re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}',s,re.S)
words=re.findall(r"[A-Za-z0-9$\\]+(?:[-–][A-Za-z0-9$\\]+)*",m.group(1))
print('abstract rough words',len(words))
