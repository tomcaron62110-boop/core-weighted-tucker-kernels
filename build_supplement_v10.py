from pathlib import Path
import re
ROOT=Path(__file__).resolve().parents[1]
s=(ROOT/'SUPPLEMENTARY_ESWA_v9.tex').read_text()

# Update protocol with K-STTM and multiclass wording.
s=s.replace(
"DuSK uses CP rank $R\\in\\{2,3\\}$ and $g\\in\\{0.5,1,2\\}$. The adaptive diagnostic uses $\\lambda\\in\\{0,.25,.5,.75,1\\}$, selected only inside the training partition.",
"DuSK uses CP rank $R\\in\\{2,3\\}$ and $g\\in\\{0.5,1,2\\}$. K-STTM uses the samplewise TT-SVD option described by Chen et al.; TT ranks $2,3,4$ are considered for matrices and $(2,2),(3,3)$ for third-order tensors, with $\\sigma\\in\\{0.5,1,2\\}$ and both Prod/Sum constructions selected inside the inner CV. The adaptive diagnostic uses $\\lambda\\in\\{0,.25,.5,.75,1\\}$, selected only inside the training partition. For Indian Pines, the same PSD Gram matrices are supplied to libsvm's standard one-versus-one multiclass SVC; the one-versus-rest score layout is used only for macro-AUC calculation."
)

# Add K-STTM rows to complete binary metric summary.
s=s.replace("Digits 3/8 & DuSK & 0.989 & 0.989 & 0.998 & 0.992 & 0.986 & 0.989\\\\\n",
            "Digits 3/8 & DuSK & 0.989 & 0.989 & 0.998 & 0.992 & 0.986 & 0.989\\\\\nDigits 3/8 & K-STTM & 0.982 & 0.982 & 0.997 & 0.983 & 0.981 & 0.982\\\\\n")
s=s.replace("LFW & DuSK & 0.956 & 0.956 & 0.991 & 0.970 & 0.942 & 0.957\\\\\n",
            "LFW & DuSK & 0.956 & 0.956 & 0.991 & 0.970 & 0.942 & 0.957\\\\\nLFW & K-STTM & 0.941 & 0.941 & 0.986 & 0.940 & 0.942 & 0.941\\\\\n")
s=s.replace("Stereo RGB & DuSK & 0.706 & 0.706 & 0.755 & 0.787 & 0.624 & 0.728\\\\\n",
            "Stereo RGB & DuSK & 0.706 & 0.706 & 0.755 & 0.787 & 0.624 & 0.728\\\\\nStereo RGB & K-STTM & 0.683 & 0.683 & 0.738 & 0.724 & 0.642 & 0.695\\\\\n")

# Effect size rows.
s=s.replace("Digits 3/8 & WSEK & -0.019 & -0.025 & -0.013\\\\\n",
            "Digits 3/8 & WSEK & -0.019 & -0.025 & -0.013\\\\\nDigits 3/8 & K-STTM & -0.014 & -0.018 & -0.010\\\\\n")
s=s.replace("LFW & WSEK & -0.005 & -0.019 & 0.009\\\\\n",
            "LFW & WSEK & -0.005 & -0.019 & 0.009\\\\\nLFW & K-STTM & -0.018 & -0.037 & 0.001\\\\\n")
s=s.replace("Stereo RGB & WSEK & 0.090 & 0.052 & 0.127\\\\\n",
            "Stereo RGB & WSEK & 0.090 & 0.052 & 0.127\\\\\nStereo RGB & K-STTM & 0.082 & 0.029 & 0.135\\\\\n")

# Model selection audit K-STTM note.
s=s.replace(
"Complete frequencies are supplied in \\texttt{hyperparameter\\_selection\\_frequencies.csv} and \\texttt{adaptive\\_lambda\\_frequencies.csv}.",
"For K-STTM, the stereo task selected rank $(3,3)$ with the Sum construction and $\\sigma=0.5$ in 12 of 25 outer folds; on Indian Pines the two most frequent settings were rank $(2,2)$ with Prod/$\\sigma=0.5$ and Sum/$\\sigma=0.5$, each in 8 of 20 outer folds. Complete K-STTM choices are supplied in \\texttt{ksttm\\_v10\\_selections.csv} and \\texttt{results/hsi\\_v8/ksttm\\_selection.csv}; the remaining frequencies are supplied in \\texttt{hyperparameter\\_selection\\_frequencies.csv} and \\texttt{adaptive\\_lambda\\_frequencies.csv}."
)

# Add deterministic/regression section before reproducibility.
regsec=r'''
\section{Deterministic-representation and K-STTM regression checks}
The deterministic HOSVD convention was stress-tested by applying two different orthonormal rotations to an exactly tied two-dimensional singular subspace before canonicalization. Because the canonicalization operates on the tied-subspace projector, both inputs recover the same basis to $2.22\times10^{-16}$ maximum absolute difference; the corresponding projector difference is $1.11\times10^{-16}$.

The K-STTM implementation was independently checked in three ways. First, full-rank samplewise TT-SVD reconstructs random third-order tensors with relative errors $5.88\times10^{-16}$ and $7.50\times10^{-16}$. Second, with linear fiber kernels, K-STTM-Prod agrees with the direct tensor Frobenius inner product to $8.88\times10^{-15}$ absolute error ($1.07\times10^{-15}$ relative error). Third, normalized Gaussian Prod and Sum Gram matrices on a fixed random regression set have minimum eigenvalues 0.0828 and 0.0117, respectively. The complete machine-readable values are in \texttt{results/v10\_regression\_checks.json}.

These checks are regression tests for implementation correctness; they are not additional predictive-performance experiments.
'''
s=s.replace("\\section{Reproducibility note}",regsec+"\n\\section{Reproducibility note}")

# Strengthen reproducibility/AI statement.
s=s.replace(
"The historical ADNI numbers from the preliminary preprint are not part of the evidence for the corrected kernel and are intentionally excluded from this supplement.",
"The historical ADNI numbers from the preliminary preprint are not part of the evidence for the corrected kernel and are intentionally excluded from this supplement. AI assistance was used for language/organization and portions of experimental-code drafting; all such code was manually reviewed and accepted only after analytic-identity checks, the regression tests above, fixed-seed reruns, and agreement between raw CSV outputs and manuscript tables. AI was not used to choose favorable outcomes, suppress unfavorable baselines, or alter labels/data."
)

# HSI K-STTM row and performance note.
s=s.replace("DuSK & -0.071 & [-0.127, -0.016]\\\\\n",
            "DuSK & -0.071 & [-0.127, -0.016]\\\\\nK-STTM & -0.149 & [-0.201, -0.097]\\\\\n")
s=s.replace(
"Across outer folds the mean training size changes from 309.0 before purging to 217.6 after purging.",
"Under the same spatially disjoint protocol, K-STTM obtains $0.370\\pm0.023$ balanced accuracy and $0.715\\pm0.013$ macro one-versus-rest AUC, illustrating that its strong Stereo result does not automatically transfer to the HSI task. Across outer folds the mean training size changes from 309.0 before purging to 217.6 after purging."
)

out=ROOT/'SUPPLEMENTARY_ESWA_v10.tex'; out.write_text(s); print(out)
