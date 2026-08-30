import os, time, math, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import qr
from sklearn.datasets import load_digits
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, StratifiedGroupKFold
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, f1_score, confusion_matrix
from skimage import data as skdata

SEED=20260828
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('ESWA_OUT', ROOT / 'results'))
OUT.mkdir(parents=True, exist_ok=True)
C_GRID=[0.1,1.0,10.0]
A_GRID=[0.5,1.0,2.0]
G_GRID=[0.5,1.0,2.0]
P_EXTRA=[0.0,1.0]
LAMBDA_GRID=[0.0,0.25,0.5,0.75,1.0]

# ---------- tensor algebra ----------
def unfold(X,mode):
    return np.reshape(np.moveaxis(X,mode,0),(X.shape[mode],-1))
def mode_product(X,M,mode):
    return np.moveaxis(np.tensordot(M,X,axes=(1,mode)),0,mode)
def canonical_basis(U,s,r,tol=1e-8):
    U=U[:,:r].copy(); s=np.asarray(s[:r]).copy(); scale=max(float(s[0]) if len(s) else 0.0,1.0)
    st=0
    while st<r:
        en=st+1
        while en<r and abs(float(s[en])-float(s[st]))<=tol*scale: en+=1
        if en-st==1:
            j=int(np.argmax(np.abs(U[:,st])))
            if U[j,st]<0: U[:,st]*=-1
        else:
            P=U[:,st:en]@U[:,st:en].T
            Q,_,_=qr(P,mode='economic',pivoting=True); Q=Q[:,:en-st]
            for c in range(Q.shape[1]):
                j=int(np.argmax(np.abs(Q[:,c])))
                if Q[j,c]<0: Q[:,c]*=-1
            U[:,st:en]=Q
        st=en
    return U

def hosvd(X,max_rank):
    U=[]; S=[]
    for k,r in enumerate(max_rank):
        uk,sk,_=np.linalg.svd(unfold(X,k),full_matrices=False)
        rr=min(r,uk.shape[1]); U.append(canonical_basis(uk,sk,rr)); S.append(sk[:rr].copy())
    G=X.copy()
    for k,uk in enumerate(U): G=mode_product(G,uk.T,k)
    return G,U,S

def slice_dec(dec,rank):
    G,U,S=dec; sl=tuple(slice(0,r) for r in rank)
    return G[sl], [U[k][:,:rank[k]] for k in range(len(rank))], [S[k][:rank[k]] for k in range(len(rank))]

def reconstruct(G,U):
    X=G.copy()
    for k,uk in enumerate(U): X=mode_product(X,uk,k)
    return X

def normalize_gram(K):
    K=np.asarray(K,float); d=np.maximum(np.diag(K),1e-14)
    K=K/np.sqrt(np.outer(d,d)); return 0.5*(K+K.T)

def normalize_rows(F): return F/(np.linalg.norm(F,axis=1,keepdims=True)+1e-14)

def rbf_gram(F,gamma):
    q=np.sum(F*F,axis=1); d2=np.maximum(q[:,None]+q[None,:]-2*F@F.T,0)
    return np.exp(-gamma*d2)

def base_matrix(A,B,a,kind):
    # A: I x r, B: I x s, output r x s
    if kind=='linear': return A.T@B
    diff=A.T[:,None,:]-B.T[None,:,:]
    if kind=='gaussian': return np.exp(-np.sum(diff*diff,axis=2)/(2*a*a))
    if kind=='mexhat':
        z2=(diff/a)**2
        return np.prod((1-z2)*np.exp(-0.5*z2),axis=2)
    raise ValueError(kind)

def core_pair(dx,dy,rank,a,kind):
    Gx,Ux,_=slice_dec(dx,rank); Gy,Uy,_=slice_dec(dy,rank)
    T=Gx
    for k in range(len(rank)):
        K=base_matrix(Ux[k],Uy[k],a,kind)
        T=mode_product(T,K.T,k)
    return float(np.sum(T*Gy))

def _factor_kernel_batch(Ub, Ua, a, kind):
    # Ub: B x I x r, Ua: n x I x r -> B x n x r x r
    if kind=='linear':
        return np.einsum('bip,niq->bnpq',Ub,Ua,optimize=True)
    if kind=='gaussian':
        qb=np.sum(Ub*Ub,axis=1); qa=np.sum(Ua*Ua,axis=1)
        dot=np.einsum('bip,niq->bnpq',Ub,Ua,optimize=True)
        d2=np.maximum(qb[:,None,:,None]+qa[None,:,None,:]-2*dot,0)
        return np.exp(-d2/(2*a*a))
    if kind=='mexhat':
        diff=Ub[:,None,:,:,None]-Ua[None,:,:,:,None]  # wrong placeholder, replaced below
    raise ValueError(kind)

def _mexhat_kernel_batch(Ub,Ua,a):
    # Exact separable Mexican-Hat factor kernel.  Accumulate over the original
    # coordinate dimension instead of materializing B x n x r x r x I.  This
    # is algebraically identical to the direct product but substantially lowers
    # temporary memory and improves HSI runtime.
    X=np.transpose(Ub,(0,2,1)); Y=np.transpose(Ua,(0,2,1))
    B,r,I=X.shape; n,s,_=Y.shape
    out=np.ones((B,n,r,s),dtype=float)
    aa=a*a
    for i in range(I):
        diff=X[:,None,:,None,i]-Y[None,:,None,:,i]
        z2=(diff*diff)/aa
        out *= (1-z2)*np.exp(-0.5*z2)
    return out

def exact_cw_gram(decs,rank,a,kind,batch=24):
    n=len(decs); N=len(rank)
    sliced=[slice_dec(d,rank) for d in decs]
    G=np.stack([x[0] for x in sliced])
    Us=[np.stack([x[1][k] for x in sliced]) for k in range(N)]
    Kout=np.empty((n,n),float)
    for st in range(0,n,batch):
        en=min(n,st+batch); Ks=[]
        for k in range(N):
            if kind=='mexhat': Km=_mexhat_kernel_batch(Us[k][st:en],Us[k],a)
            else: Km=_factor_kernel_batch(Us[k][st:en],Us[k],a,kind)
            Ks.append(Km)
        Gb=G[st:en]
        if N==2:
            vals=np.einsum('bpq,bjpr,bjqs,jrs->bj',Gb,Ks[0],Ks[1],G,optimize=True)
        elif N==3:
            # Sequential contractions avoid an einsum path that can create very large
            # intermediates for HSI spectral ranks (e.g. 3x3x8). This is algebraically
            # identical to the five-operand contraction above.
            T=np.einsum('bpqr,bjpa->bjaqr',Gb,Ks[0],optimize=False)
            T=np.einsum('bjaqr,bjqc->bjacr',T,Ks[1],optimize=False)
            T=np.einsum('bjacr,bjrd->bjacd',T,Ks[2],optimize=False)
            vals=np.einsum('bjacd,jacd->bj',T,G,optimize=False)
        else:
            raise ValueError('fast exact Gram supports order 2 or 3')
        Kout[st:en]=vals
    return normalize_gram(Kout)

def tucker_linear_gram(decs,rank):
    rows=[]
    for d in decs:
        G,U,_=slice_dec(d,rank); rows.append(reconstruct(G,U).ravel())
    F=normalize_rows(np.vstack(rows)); return F@F.T

# ---------- WSEK (Eq. 13 in Kour et al.) ----------
def wsek_gram(decs,rank,g,p):
    n=len(decs); K=np.ones((n,n),float)
    for mode,r in enumerate(rank):
        cols=[]
        for a in range(r):
            cols.append(np.vstack([d[1][mode][:,a]*(max(float(d[2][mode][a]),1e-14)**p) for d in decs]))
        sim=np.zeros((n,n),float)
        for a in range(r):
            Xa=cols[a]; qa=np.sum(Xa*Xa,axis=1)
            for b in range(r):
                Xb=cols[b]; qb=np.sum(Xb*Xb,axis=1)
                d2=np.maximum(qa[:,None]+qb[None,:]-2*Xa@Xb.T,0)
                sim += np.exp(-d2/(2*g*g))
        K *= sim
    return normalize_gram(K)

# ---------- deterministic CP / DuSK ----------
def khatri_rao(factors):
    # factors list [A,B,...], same R, row ordering compatible with C-order reshape
    R=factors[0].shape[1]
    out=factors[0]
    for F in factors[1:]:
        out=np.einsum('ir,jr->ijr',out,F,optimize=True).reshape(out.shape[0]*F.shape[0],R)
    return out

def canonicalize_cp(factors):
    N=len(factors); R=factors[0].shape[1]
    # balance scaling equally across modes
    weights=np.ones(R)
    for r in range(R):
        norms=[max(np.linalg.norm(F[:,r]),1e-14) for F in factors]
        w=float(np.prod(norms)); weights[r]=w
        scale=w**(1.0/N)
        for k in range(N): factors[k][:,r]=factors[k][:,r]/norms[k]*scale
        # fix signs in first N-1 modes, compensate in last
        for k in range(N-1):
            j=int(np.argmax(np.abs(factors[k][:,r])))
            if factors[k][j,r]<0:
                factors[k][:,r]*=-1; factors[-1][:,r]*=-1
    order=np.argsort(-weights)
    return [F[:,order] for F in factors]

def cp_decompose(X,R,iters=25,reg=1e-6):
    N=X.ndim
    if N==2:
        U,s,Vt=np.linalg.svd(X,full_matrices=False); rr=min(R,len(s));
        A=U[:,:rr]*np.sqrt(s[:rr])[None,:]; B=Vt[:rr,:].T*np.sqrt(s[:rr])[None,:]
        return canonicalize_cp([A,B])
    if N!=3: raise ValueError('CP baseline implemented for 2D/3D tensors')
    fac=[]
    for k in range(3):
        u,_,_=np.linalg.svd(unfold(X,k),full_matrices=False); fac.append(u[:,:R].copy())
    A,B,C=fac
    for _ in range(iters):
        KR=khatri_rao([B,C]); H=(B.T@B)*(C.T@C)+reg*np.eye(R); A=(unfold(X,0)@KR)@np.linalg.pinv(H)
        KR=khatri_rao([A,C]); H=(A.T@A)*(C.T@C)+reg*np.eye(R); B=(unfold(X,1)@KR)@np.linalg.pinv(H)
        KR=khatri_rao([A,B]); H=(A.T@A)*(B.T@B)+reg*np.eye(R); C=(unfold(X,2)@KR)@np.linalg.pinv(H)
        A,B,C=canonicalize_cp([A,B,C])
    return [A,B,C]

def dusk_gram(cp_reps,R,g):
    n=len(cp_reps); N=len(cp_reps[0]); K=np.zeros((n,n),float)
    # sum over component pairs of products over modes
    for r in range(R):
        for s in range(R):
            term=np.ones((n,n),float)
            for mode in range(N):
                Xa=np.vstack([rep[mode][:,r] for rep in cp_reps]); Xb=np.vstack([rep[mode][:,s] for rep in cp_reps])
                qa=np.sum(Xa*Xa,axis=1); qb=np.sum(Xb*Xb,axis=1)
                d2=np.maximum(qa[:,None]+qb[None,:]-2*Xa@Xb.T,0)
                term *= np.exp(-d2/(2*g*g))
            K += term
    return normalize_gram(K)

# ---------- coupled RFF ----------
def rff_params(kind,dim,a,D,rng):
    if kind=='gaussian': W=rng.normal(scale=1.0/a,size=(D,dim))
    elif kind=='mexhat':
        signs=rng.choice([-1.0,1.0],size=(D,dim)); W=signs*np.sqrt(rng.chisquare(df=3,size=(D,dim)))/a
    else: raise ValueError(kind)
    b=rng.uniform(0,2*np.pi,size=D); return W,b

def coupled_rff_features(decs,rank,a,kind,D,seed):
    rng=np.random.default_rng(seed); N=len(rank); pars=[]
    for k in range(N): pars.append(rff_params(kind,decs[0][1][k].shape[0],a,D,rng))
    rows=[]
    for dec in decs:
        G,U,_=slice_dec(dec,rank); ph=[]
        for k in range(N):
            W,b=pars[k]; ph.append(np.sqrt(2.0)*np.cos(W@U[k] + b[:,None]))
        if N==2:
            z=np.einsum('ab,da,db->d',G,ph[0],ph[1],optimize=True)
        elif N==3:
            z=np.einsum('abc,da,db,dc->d',G,ph[0],ph[1],ph[2],optimize=True)
        else:
            raise ValueError('RFF supports order 2 or 3')
        rows.append(z/np.sqrt(D))
    return normalize_rows(np.vstack(rows))

# ---------- datasets ----------
def norm_tensor(X):
    X=np.asarray(X,float); X=X-X.mean(); return X/(np.linalg.norm(X)+1e-14)

def digits_binary(a=3,b=8):
    ds=load_digits(); ids=np.flatnonzero(np.isin(ds.target,[a,b])); X=np.stack([norm_tensor(ds.images[i]/16.0) for i in ids]); y=(ds.target[ids]==b).astype(int)
    return X,y,None

def digits_multiclass(classes=(3,8,9)):
    ds=load_digits(); ids=np.flatnonzero(np.isin(ds.target,classes)); X=np.stack([norm_tensor(ds.images[i]/16.0) for i in ids]); mp={c:i for i,c in enumerate(classes)}; y=np.array([mp[int(c)] for c in ds.target[ids]])
    return X,y,None

def lfw_face():
    X=skdata.lfw_subset(); y=np.array([1]*100+[0]*100); return np.stack([norm_tensor(x) for x in X]),y,None

def stereo_depth():
    L,_,D=skdata.stereo_motorcycle(); L=L.astype(float)/255.0
    ps=20; stride=20; patches=[]; vals=[]; coords=[]
    for i in range(0,L.shape[0]-ps+1,stride):
        for j in range(0,L.shape[1]-ps+1,stride):
            dp=D[i:i+ps,j:j+ps]; f=np.isfinite(dp)
            if f.mean()>=0.95:
                patches.append(L[i:i+ps,j:j+ps]); vals.append(float(np.median(dp[f]))); coords.append((i,j))
    vals=np.array(vals); lo,hi=np.percentile(vals,[30,70]); keep=(vals<=lo)|(vals>=hi)
    X=np.stack([norm_tensor(patches[i]) for i in np.flatnonzero(keep)]); y=(vals[keep]>=hi).astype(int); c=np.array(coords)[keep]
    groups=(c[:,0]//80)*100+(c[:,1]//80)
    return X,y,groups

# ---------- CV ----------
def binary_metrics(y,p,s):
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,p), balanced_accuracy=balanced_accuracy_score(y,p), auc=roc_auc_score(y,s),
                sensitivity=tp/(tp+fn), specificity=tn/(tn+fp), f1=f1_score(y,p))

def split_repeats(y,groups,repeats=5,n_splits=5):
    if groups is None:
        for rep in range(repeats):
            cv=StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=SEED+100*rep)
            yield rep,list(cv.split(np.zeros(len(y)),y))
    else:
        for rep in range(repeats):
            cv=StratifiedGroupKFold(n_splits=n_splits,shuffle=True,random_state=SEED+100*rep)
            yield rep,list(cv.split(np.zeros(len(y)),y,groups))

def inner_splits(ytr,gtr,seed,n_splits=3):
    if gtr is None:
        cv=StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=seed); return list(cv.split(np.zeros(len(ytr)),ytr))
    cv=StratifiedGroupKFold(n_splits=n_splits,shuffle=True,random_state=seed); return list(cv.split(np.zeros(len(ytr)),ytr,gtr))

def tune_kernel_candidates(y,train_idx,candidates,inner_local,Cgrid,score_metric='balanced'):
    best=(-1,None,None)
    for key,K in candidates.items():
        for C in Cgrid:
            vals=[]
            for ai,bi in inner_local:
                tr=train_idx[ai]; va=train_idx[bi]
                try:
                    clf=SVC(kernel='precomputed',C=C,max_iter=20000,tol=1e-4)
                    clf.fit(K[np.ix_(tr,tr)],y[tr]); vals.append(balanced_accuracy_score(y[va],clf.predict(K[np.ix_(va,tr)])))
                except Exception:
                    vals.append(0.0)
            v=float(np.mean(vals))
            if v>best[0]+1e-12: best=(v,key,C)
    return best

def nested_binary(y,groups,candidates,repeats=5):
    n=len(y); allrows=[]; sels=[]
    for rep,folds in split_repeats(y,groups,repeats):
        pred=np.full(n,-1,int); score=np.full(n,np.nan)
        for f,(tr,te) in enumerate(folds):
            gtr=None if groups is None else groups[tr]
            inn=inner_splits(y[tr],gtr,SEED+rep*1000+f)
            v,key,C=tune_kernel_candidates(y,tr,candidates,inn,C_GRID)
            K=candidates[key]; clf=SVC(kernel='precomputed',C=C,max_iter=20000,tol=1e-4)
            clf.fit(K[np.ix_(tr,tr)],y[tr]); pred[te]=clf.predict(K[np.ix_(te,tr)]); score[te]=clf.decision_function(K[np.ix_(te,tr)])
            sels.append(dict(repeat=rep,fold=f,setting=key,C=C,inner_balacc=v))
        d=binary_metrics(y,pred,score); d['repeat']=rep; allrows.append(d)
    return pd.DataFrame(allrows),pd.DataFrame(sels)

def nested_fusion(y,groups,wsek,cw,repeats=5):
    n=len(y); rows=[]; sels=[]
    for rep,folds in split_repeats(y,groups,repeats):
        pred=np.full(n,-1,int); score=np.full(n,np.nan)
        for f,(tr,te) in enumerate(folds):
            gtr=None if groups is None else groups[tr]; inn=inner_splits(y[tr],gtr,SEED+50000+rep*1000+f)
            _,wk,_=tune_kernel_candidates(y,tr,wsek,inn,C_GRID)
            _,ck,_=tune_kernel_candidates(y,tr,cw,inn,C_GRID)
            best=(-1,None,None)
            for lam in LAMBDA_GRID:
                K=lam*cw[ck]+(1-lam)*wsek[wk]
                for C in C_GRID:
                    vals=[]
                    for ai,bi in inn:
                        a=tr[ai]; b=tr[bi]; clf=SVC(kernel='precomputed',C=C,max_iter=20000,tol=1e-4); clf.fit(K[np.ix_(a,a)],y[a]); vals.append(balanced_accuracy_score(y[b],clf.predict(K[np.ix_(b,a)])))
                    v=float(np.mean(vals))
                    if v>best[0]+1e-12: best=(v,lam,C)
            v,lam,C=best; K=lam*cw[ck]+(1-lam)*wsek[wk]; clf=SVC(kernel='precomputed',C=C,max_iter=20000,tol=1e-4)
            clf.fit(K[np.ix_(tr,tr)],y[tr]); pred[te]=clf.predict(K[np.ix_(te,tr)]); score[te]=clf.decision_function(K[np.ix_(te,tr)])
            sels.append(dict(repeat=rep,fold=f,wsek=wk,cw=ck,lam=lam,C=C,inner_balacc=v))
        d=binary_metrics(y,pred,score); d['repeat']=rep; rows.append(d)
    return pd.DataFrame(rows),pd.DataFrame(sels)


def nested_fusion_selected(y,groups,wsek,cw,wsel,csel,repeats=5):
    n=len(y); rows=[]; sels=[]
    wmap={(int(r.repeat),int(r.fold)):r.setting for r in wsel.itertuples()}
    cmap={(int(r.repeat),int(r.fold)):r.setting for r in csel.itertuples()}
    for rep,folds in split_repeats(y,groups,repeats):
        pred=np.full(n,-1,int); score=np.full(n,np.nan)
        for f,(tr,te) in enumerate(folds):
            gtr=None if groups is None else groups[tr]; inn=inner_splits(y[tr],gtr,SEED+rep*1000+f)
            wk=wmap[(rep,f)]; ck=cmap[(rep,f)]
            best=(-1,None,None)
            for lam in LAMBDA_GRID:
                K=lam*cw[ck]+(1-lam)*wsek[wk]
                for C in C_GRID:
                    vals=[]
                    for ai,bi in inn:
                        a=tr[ai]; b=tr[bi]; clf=SVC(kernel='precomputed',C=C,max_iter=20000,tol=1e-4); clf.fit(K[np.ix_(a,a)],y[a]); vals.append(balanced_accuracy_score(y[b],clf.predict(K[np.ix_(b,a)])))
                    v=float(np.mean(vals))
                    if v>best[0]+1e-12: best=(v,lam,C)
            v,lam,C=best; K=lam*cw[ck]+(1-lam)*wsek[wk]; clf=SVC(kernel='precomputed',C=C,max_iter=20000,tol=1e-4)
            clf.fit(K[np.ix_(tr,tr)],y[tr]); pred[te]=clf.predict(K[np.ix_(te,tr)]); score[te]=clf.decision_function(K[np.ix_(te,tr)])
            sels.append(dict(repeat=rep,fold=f,wsek=wk,cw=ck,lam=lam,C=C,inner_balacc=v))
        d=binary_metrics(y,pred,score); d['repeat']=rep; rows.append(d)
    return pd.DataFrame(rows),pd.DataFrame(sels)

def summarize(df,name,method):
    out=[]
    for m in ['accuracy','balanced_accuracy','auc','sensitivity','specificity','f1']:
        x=df[m].to_numpy(); out.append(dict(dataset=name,method=method,metric=m,mean=x.mean(),sd=x.std(ddof=1),ci95_half=2.776*x.std(ddof=1)/math.sqrt(len(x)) if len(x)==5 else 2.262*x.std(ddof=1)/math.sqrt(len(x))))
    return out

# ---------- candidate construction ----------
def rank_grid_for(X):
    if X.ndim==2: return [(2,2),(3,3),(4,4)]
    if X.ndim==3: return [(2,2,2),(3,3,2)]
    raise ValueError(f'unsupported order {X.ndim}')

def build_candidates(X,decs,cp_reps_by_rank):
    ranks=rank_grid_for(X[0]); N=X[0].ndim
    flat=normalize_rows(X.reshape(len(X),-1)); fam={}
    fam['Vector RBF']={f'gamma={g}':rbf_gram(flat,g) for g in [0.1,0.5,2.0,8.0]}
    fam['Tucker linear']={f'rank={r}':tucker_linear_gram(decs,r) for r in ranks}
    fam['WSEK']={}
    pgrid=sorted(set(P_EXTRA+[1.0/N]))
    for r in ranks:
        for p in pgrid:
            for g in G_GRID: fam['WSEK'][f'rank={r};p={p:.4g};g={g}']=wsek_gram(decs,r,g,p)
    fam['CW Gaussian']={}; fam['CW Mexican Hat']={}
    for r in ranks:
        for a in A_GRID:
            fam['CW Gaussian'][f'rank={r};a={a}']=exact_cw_gram(decs,r,a,'gaussian')
            fam['CW Mexican Hat'][f'rank={r};a={a}']=exact_cw_gram(decs,r,a,'mexhat')
    fam['DuSK']={}
    for R,reps in cp_reps_by_rank.items():
        for g in G_GRID: fam['DuSK'][f'CP-rank={R};g={g}']=dusk_gram(reps,R,g)
    return fam

def run_dataset(name,X,y,groups,repeats=5):
    print('\nDATA',name,X.shape,'n',len(y),flush=True); ranks=rank_grid_for(X[0]); max_rank=tuple(max(r[k] for r in ranks) for k in range(X[0].ndim))
    t=time.perf_counter(); decs=[hosvd(x,max_rank) for x in X]; htime=time.perf_counter()-t; print('HOSVD',htime,flush=True)
    cp_reps={}
    for R in [2,3]:
        t=time.perf_counter(); cp_reps[R]=[cp_decompose(x,R) for x in X]; print('CP',R,time.perf_counter()-t,flush=True)
    t=time.perf_counter(); fam=build_candidates(X,decs,cp_reps); print('kernels',time.perf_counter()-t,flush=True)
    summaries=[]; repeats_all=[]; sels_all=[]; sel_by_method={}
    for method,cands in fam.items():
        print('CV',method,len(cands),flush=True); rd,sd=nested_binary(y,groups,cands,repeats); sel_by_method[method]=sd.copy(); rd.insert(0,'method',method); rd.insert(0,'dataset',name); sd.insert(0,'method',method); sd.insert(0,'dataset',name)
        repeats_all.append(rd); sels_all.append(sd); summaries+=summarize(rd,name,method)
    print('CV Adaptive fusion',flush=True); rd,sd=nested_fusion_selected(y,groups,fam['WSEK'],fam['CW Mexican Hat'],sel_by_method['WSEK'],sel_by_method['CW Mexican Hat'],repeats); rd.insert(0,'method','Adaptive CW-WSEK fusion'); rd.insert(0,'dataset',name); sd.insert(0,'method','Adaptive CW-WSEK fusion'); sd.insert(0,'dataset',name)
    repeats_all.append(rd); sels_all.append(sd); summaries+=summarize(rd,name,'Adaptive CW-WSEK fusion')
    return pd.DataFrame(summaries),pd.concat(repeats_all,ignore_index=True),pd.concat(sels_all,ignore_index=True),decs,dict(hosvd_seconds=htime)

# ---------- multiclass supplementary ----------
def multiclass_cv(X,y,repeats=3):
    ranks=rank_grid_for(X[0]); max_rank=tuple(max(r[k] for r in ranks) for k in range(X[0].ndim)); decs=[hosvd(x,max_rank) for x in X]
    flat=normalize_rows(X.reshape(len(X),-1)); methods={
        'Vector RBF': {'g=0.5':rbf_gram(flat,0.5),'g=2':rbf_gram(flat,2.0)},
        'Tucker linear': {f'r={r}':tucker_linear_gram(decs,r) for r in ranks},
        'CW Mexican Hat': {f'r={r};a={a}':exact_cw_gram(decs,r,a,'mexhat') for r in ranks[:2] for a in [0.5,1.0,2.0]}
    }
    rows=[]
    for method,cands in methods.items():
        for rep in range(repeats):
            cv=StratifiedKFold(5,shuffle=True,random_state=SEED+rep); pred=np.full(len(y),-1)
            for f,(tr,te) in enumerate(cv.split(np.zeros(len(y)),y)):
                inn=list(StratifiedKFold(3,shuffle=True,random_state=SEED+1000+rep*10+f).split(np.zeros(len(tr)),y[tr]))
                best=(-1,None,None)
                for key,K in cands.items():
                    for C in C_GRID:
                        vals=[]
                        for ai,bi in inn:
                            a=tr[ai]; b=tr[bi]; clf=SVC(kernel='precomputed',C=C); clf.fit(K[np.ix_(a,a)],y[a]); vals.append(balanced_accuracy_score(y[b],clf.predict(K[np.ix_(b,a)])))
                        if np.mean(vals)>best[0]: best=(np.mean(vals),key,C)
                _,key,C=best; K=cands[key]; clf=SVC(kernel='precomputed',C=C); clf.fit(K[np.ix_(tr,tr)],y[tr]); pred[te]=clf.predict(K[np.ix_(te,tr)])
            rows.append(dict(method=method,repeat=rep,balanced_accuracy=balanced_accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro')))
    return pd.DataFrame(rows)

# ---------- synthetic seed robustness ----------
def orth(A): return np.linalg.qr(A)[0]
def synth(seed,scenario,nclass=70,shape=(10,9,8),rank=(3,3,2)):
    rng=np.random.default_rng(seed); U0=[orth(rng.normal(size=(shape[k],rank[k]))) for k in range(3)]; Ualt=orth(U0[0]+0.45*rng.normal(size=U0[0].shape)); G0=rng.normal(scale=.22,size=rank); S=np.zeros(rank); S[0,1,0]=1; S[1,0,1]=-.9; S[2,2,0]=.7
    Xs=[]; ys=[]
    for y in [0,1]:
        sg=-1 if y==0 else 1
        for _ in range(nclass):
            if scenario=='core': U=[orth(U0[k]+.04*rng.normal(size=U0[k].shape)) for k in range(3)]; G=G0+sg*.27*S+rng.normal(scale=.20,size=rank)
            else:
                U=[orth((U0[0] if y==0 else Ualt)+.045*rng.normal(size=U0[0].shape))]+[orth(U0[k]+.04*rng.normal(size=U0[k].shape)) for k in [1,2]]; G=G0+rng.normal(scale=.23,size=rank)
            X=reconstruct(G,U)+rng.normal(scale=.055,size=shape); Xs.append(norm_tensor(X)); ys.append(y)
    p=rng.permutation(len(ys)); return np.stack(Xs)[p],np.array(ys)[p]

def synth_robustness(nseeds=20):
    rows=[]
    for si in range(nseeds):
        for scen in ['core','factor']:
            X,y=synth(SEED+100+si,scen); dec=[hosvd(x,(3,3,2)) for x in X]
            Ks={'WSEK':wsek_gram(dec,(3,3,2),1.0,1/3),'CW MexHat':exact_cw_gram(dec,(3,3,2),1.0,'mexhat')}
            Ks['Fusion 0.5']=0.5*Ks['WSEK']+0.5*Ks['CW MexHat']
            cv=StratifiedKFold(5,shuffle=True,random_state=SEED+si)
            for m,K in Ks.items():
                pred=np.full(len(y),-1)
                for tr,te in cv.split(np.zeros(len(y)),y):
                    clf=SVC(kernel='precomputed',C=1.0); clf.fit(K[np.ix_(tr,tr)],y[tr]); pred[te]=clf.predict(K[np.ix_(te,tr)])
                rows.append(dict(seed_index=si,scenario=scen,method=m,balanced_accuracy=balanced_accuracy_score(y,pred)))
        print('synth seed',si,flush=True)
    return pd.DataFrame(rows)

# ---------- CRFF tradeoff and end-to-end runtime ----------
def crff_tradeoff(X,y,decs,rank=(3,3),a=1.0,kind='mexhat'):
    # fixed benchmark settings, 5-fold CV; diagnostic rather than model-selection comparison
    rows=[]; Kexact=exact_cw_gram(decs,rank,a,kind)
    cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
    # exact
    t0=time.perf_counter(); pred=np.full(len(y),-1); scores=np.full(len(y),np.nan)
    for tr,te in cv.split(np.zeros(len(y)),y):
        clf=SVC(kernel='precomputed',C=1.0); clf.fit(Kexact[np.ix_(tr,tr)],y[tr]); pred[te]=clf.predict(Kexact[np.ix_(te,tr)]); scores[te]=clf.decision_function(Kexact[np.ix_(te,tr)])
    tfit=time.perf_counter()-t0
    rows.append(dict(D='exact',balanced_accuracy=balanced_accuracy_score(y,pred),auc=roc_auc_score(y,scores),feature_seconds=np.nan,cv_fit_seconds=tfit,array_MB=Kexact.nbytes/1e6,rel_kernel_error=0.0))
    for D in [64,128,256,512,1024,2048]:
        acc=[]; auc=[]; errs=[]; ft=[]; fit=[]
        for s in range(5):
            t0=time.perf_counter(); F=coupled_rff_features(decs,rank,a,kind,D,SEED+10000+s); ft.append(time.perf_counter()-t0)
            errs.append(np.linalg.norm(F@F.T-Kexact,'fro')/np.linalg.norm(Kexact,'fro'))
            pp=np.full(len(y),-1); ss=np.full(len(y),np.nan); t0=time.perf_counter()
            for tr,te in cv.split(np.zeros(len(y)),y):
                clf=LinearSVC(C=1.0,dual='auto',max_iter=10000); clf.fit(F[tr],y[tr]); pp[te]=clf.predict(F[te]); ss[te]=clf.decision_function(F[te])
            fit.append(time.perf_counter()-t0); acc.append(balanced_accuracy_score(y,pp)); auc.append(roc_auc_score(y,ss))
        rows.append(dict(D=D,balanced_accuracy=np.mean(acc),auc=np.mean(auc),feature_seconds=np.mean(ft),cv_fit_seconds=np.mean(fit),array_MB=len(y)*D*8/1e6,rel_kernel_error=np.mean(errs)))
        print('CRFF D',D,flush=True)
    return pd.DataFrame(rows)

def runtime_e2e(X,y,sizes,rank,a=1.0):
    rows=[]
    rng=np.random.default_rng(SEED)
    for n in sizes:
        ids=np.sort(rng.choice(len(X),n,replace=False)) if n<len(X) else np.arange(len(X)); XX=X[ids]; yy=y[ids]
        for rep in range(3):
            t0=time.perf_counter(); dec=[hosvd(x,rank) for x in XX]; th=time.perf_counter()-t0
            t0=time.perf_counter(); K=exact_cw_gram(dec,rank,a,'mexhat'); tk=time.perf_counter()-t0
            t0=time.perf_counter(); SVC(kernel='precomputed',C=1.0).fit(K,yy); ts=time.perf_counter()-t0
            t0=time.perf_counter(); F=coupled_rff_features(dec,rank,a,'mexhat',256,SEED+rep); trff=time.perf_counter()-t0
            t0=time.perf_counter(); LinearSVC(C=1.0,dual='auto',max_iter=10000).fit(F,yy); tls=time.perf_counter()-t0
            rows.append(dict(n=n,rep=rep,hosvd_s=th,exact_gram_s=tk,kernel_svc_s=ts,crff256_s=trff,linear_svc_s=tls,exact_array_MB=K.nbytes/1e6,crff_array_MB=F.nbytes/1e6))
        print('runtime n',n,flush=True)
    return pd.DataFrame(rows)

if __name__=='__main__':
    datasets=[('Digits 3 vs 8 (all)',)+digits_binary(),('LFW face vs non-face',)+lfw_face(),('Stereo near vs far RGB patches',)+stereo_depth()]
    SS=[]; RR=[]; HH=[]; cache={}
    for name,X,y,g in datasets:
        S,R,H,D,meta=run_dataset(name,X,y,g,repeats=5); SS.append(S); RR.append(R); HH.append(H); cache[name]=(X,y,g,D)
        pd.concat(SS,ignore_index=True).to_csv(OUT/'realdata_metric_summary_partial.csv',index=False); pd.concat(RR,ignore_index=True).to_csv(OUT/'realdata_repeat_metrics_partial.csv',index=False); pd.concat(HH,ignore_index=True).to_csv(OUT/'realdata_hyperparameter_selections_partial.csv',index=False)
    S_all=pd.concat(SS,ignore_index=True); R_all=pd.concat(RR,ignore_index=True); H_all=pd.concat(HH,ignore_index=True)
    S_all.to_csv(OUT/'realdata_metric_summary.csv',index=False); R_all.to_csv(OUT/'realdata_repeat_metrics.csv',index=False); H_all.to_csv(OUT/'realdata_hyperparameter_selections.csv',index=False)

    # Paired repeat-level effect-size diagnostics relative to vector RBF.
    effect_rows=[]
    for ds,g in R_all.groupby('dataset'):
        piv=g.pivot(index='repeat',columns='method',values='balanced_accuracy'); ref=piv['Vector RBF']
        for method in piv.columns:
            if method=='Vector RBF': continue
            diff=(piv[method]-ref).dropna(); mean=float(diff.mean()); sd=float(diff.std(ddof=1)); half=2.776*sd/math.sqrt(len(diff))
            effect_rows.append(dict(dataset=ds,method=method,mean_difference_vs_vector_rbf=mean,ci95_low=mean-half,ci95_high=mean+half))
    pd.DataFrame(effect_rows).to_csv(OUT/'paired_repeat_effects_vs_vector_rbf.csv',index=False)
    H_all[H_all.method!='Adaptive CW-WSEK fusion'].groupby(['dataset','method','setting']).size().reset_index(name='outer_fold_count').to_csv(OUT/'hyperparameter_selection_frequencies.csv',index=False)
    H_all[H_all.method=='Adaptive CW-WSEK fusion'].groupby(['dataset','lam']).size().reset_index(name='outer_fold_count').to_csv(OUT/'adaptive_lambda_frequencies.csv',index=False)

    Xmc,ymc,_=digits_multiclass(); mc=multiclass_cv(Xmc,ymc,3); mc.to_csv(OUT/'multiclass_digits_3_8_9.csv',index=False)
    sr=synth_robustness(20); sr.to_csv(OUT/'synthetic_20seed_robustness.csv',index=False)
    X,y,g,decs=cache['LFW face vs non-face']; cr=crff_tradeoff(X,y,decs,rank=(3,3),a=1.0); cr.to_csv(OUT/'crff_accuracy_time_memory.csv',index=False)
    Xs,ys,_,_=cache['Stereo near vs far RGB patches']; rt=runtime_e2e(Xs,ys,[50,100,200,300],rank=(3,3,2),a=1.0); rt.to_csv(OUT/'end_to_end_runtime.csv',index=False)
    print('DONE',flush=True)
