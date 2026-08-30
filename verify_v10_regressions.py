#!/usr/bin/env python3
from pathlib import Path
import sys,json
import numpy as np
from scipy.linalg import qr
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(HERE))
import run_eswa_v7 as b
import run_ksttm_v10 as k

rng=np.random.default_rng(20260829)
# 1) Deterministic HOSVD tied-subspace canonicalization invariance.
Q,_=np.linalg.qr(rng.normal(size=(12,4)))
s=np.array([5.0,3.0,3.0,1.0])
R,_=np.linalg.qr(rng.normal(size=(2,2)))
U1=Q.copy(); U2=Q.copy(); U2[:,1:3]=U2[:,1:3]@R
C1=b.canonical_basis(U1,s,4,tol=1e-8)
C2=b.canonical_basis(U2,s,4,tol=1e-8)
hosvd_basis_max_abs=float(np.max(np.abs(C1-C2)))
hosvd_projector_max_abs=float(np.max(np.abs(C1[:,1:3]@C1[:,1:3].T-C2[:,1:3]@C2[:,1:3].T)))

# 2) K-STTM samplewise TT-SVD full-rank reconstruction + linear product identity.
X=rng.normal(size=(4,5,3)); Y=rng.normal(size=(4,5,3))
# Full attainable TT ranks for these shapes: r1<=4, r2<=3.
tx=k.tt_svd(X,(4,3)); ty=k.tt_svd(Y,(4,3))

def tt_reconstruct(cores):
    T=cores[0]
    # remove left singleton, contract consecutive TT ranks
    A=T[0]  # I1,r1
    for c in cores[1:]:
        A=np.tensordot(A,c,axes=([-1],[0]))  # dims ..., I, rnext
    return np.squeeze(A,axis=-1)
RX=tt_reconstruct(tx); RY=tt_reconstruct(ty)
rec_x=float(np.linalg.norm(RX-X)/np.linalg.norm(X)); rec_y=float(np.linalg.norm(RY-Y)/np.linalg.norm(Y))

def linear_mode(cx,cy):
    rp,I,rn=cx.shape; sp,_,sn=cy.shape
    Fx=np.transpose(cx,(0,2,1)).reshape(rp*rn,I)
    Fy=np.transpose(cy,(0,2,1)).reshape(sp*sn,I)
    return (Fx@Fy.T).reshape(rp,rn,sp,sn)
M=[linear_mode(tx[i],ty[i]) for i in range(3)]
A=M[0][0,:,0,:]; B=M[1]; C=M[2][:,0,:,0]
klin=float(np.einsum('ab,acbd,cd->',A,B,C,optimize=True))
frob=float(np.sum(X*Y))
lin_abs=abs(klin-frob); lin_rel=lin_abs/max(abs(frob),1e-14)

# 3) Gaussian K-STTM candidate PSD numerical check.
Z=np.stack([b.norm_tensor(rng.normal(size=(5,6,3))) for _ in range(20)])
reps=[k.tt_svd(z,(3,3)) for z in Z]
Kg=k.ksttm_gram(reps,1.0,'prod'); Ks=k.ksttm_gram(reps,1.0,'sum')
min_prod=float(np.linalg.eigvalsh(Kg).min()); min_sum=float(np.linalg.eigvalsh(Ks).min())

out={
 'hosvd_tied_basis_max_abs_difference':hosvd_basis_max_abs,
 'hosvd_tied_projector_max_abs_difference':hosvd_projector_max_abs,
 'ksttm_fullrank_reconstruction_relerr_X':rec_x,
 'ksttm_fullrank_reconstruction_relerr_Y':rec_y,
 'ksttm_linear_prod_abs_error_vs_frobenius':lin_abs,
 'ksttm_linear_prod_rel_error_vs_frobenius':lin_rel,
 'ksttm_gaussian_prod_min_eigenvalue':min_prod,
 'ksttm_gaussian_sum_min_eigenvalue':min_sum,
 'seed':20260829
}
(ROOT/'results'/'v10_regression_checks.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
