# generic symmetric SDP:  max n*x1  s.t. sum_terms sg*x[V] (as matrices) PSD for each spec, x0=1, 0<=x<=1
import numpy as np, cvxpy as cp, time
def cyc_blocks(Lab, seed=0):
    N1=Lab.shape[0]; K=Lab.max()+1; rng=np.random.default_rng(seed)
    r=rng.standard_normal(K); A=r[Lab]; A=A+A.T
    w,V=np.linalg.eigh(A); spaces=[]; i=0
    while i<N1:
        j=i
        while j+1<N1 and abs(w[j+1]-w[i])<1e-8*max(1,abs(w[i])): j+=1
        spaces.append(V[:,i:j+1]); i=j+1
    flatL=Lab.ravel(); P=np.repeat(np.arange(N1),N1); Q=np.tile(np.arange(N1),N1)
    def cyc(u):
        M1=np.bincount(flatL*N1+P, weights=u[Q], minlength=K*N1).reshape(K,N1)
        M2=np.bincount(flatL*N1+Q, weights=u[P], minlength=K*N1).reshape(K,N1)
        U,sv,_=np.linalg.svd(np.concatenate([M1,M2]).T,full_matrices=False); rk=(sv>1e-9*sv[0]).sum(); return U[:,:rk]
    Ws=[]; covered=[False]*len(spaces)
    for si,Vs in enumerate(spaces):
        if covered[si]: continue
        W=cyc(Vs@rng.standard_normal(Vs.shape[1])); Ws.append(W)
        for sj,V2 in enumerate(spaces):
            if not covered[sj] and np.linalg.norm(W.T@V2)>1e-6: covered[sj]=True
    return Ws
def blockcoef(W, terms, nv):
    r=W.shape[1]; G=np.zeros((nv+1,r,r))
    for a in range(r):
        for b in range(a,r):
            wt=(W[:,a][:,None]*W[:,b][None,:]).ravel(); acc=np.zeros(nv+1)
            for (Mv,sg) in terms: acc+=sg*np.bincount(Mv.ravel(),weights=wt,minlength=nv+1)
            G[:,a,b]=acc; G[:,b,a]=acc
    return G[:nv]
def solve(specs, nv, n, tag, solver='CLARABEL', extra_lin=None, log=print):
    """specs: list of (Lab, terms); var index nv means zero"""
    t0=time.time(); x=cp.Variable(nv); cons=[x[0]==1,x[1:]>=0,x[1:]<=1]; info=[]
    for si,(Lab,terms) in enumerate(specs):
        Ws=cyc_blocks(Lab)
        for W in Ws:
            G=blockcoef(W,terms,nv); nz=[v for v in range(nv) if np.abs(G[v]).max()>1e-12]
            r=W.shape[1]; Gm=G[nz].reshape(len(nz),r*r)
            Mb=cp.reshape(x[nz]@Gm,(r,r),order='C'); Mb=(Mb+Mb.T)/2
            cons.append(Mb>>0); info.append((si,W)); del G
        log(f'spec {si} blocks {sorted(W.shape[1] for W in Ws)} t={time.time()-t0:.0f}')
    prob=cp.Problem(cp.Maximize(n*x[1]),cons); prob.solve(solver=solver)
    log(f'{prob.status} {prob.value} t={time.time()-t0:.0f}')
    Zs=[]
    for si,(Lab,terms) in enumerate(specs):
        K=Lab.max()+1; Zs.append(np.zeros(K))
    for c,(si,W) in zip(cons[3:],info):
        Lab=specs[si][0]; K=Lab.max()+1
        Zs[si]+=np.bincount(Lab.ravel(),weights=(W@c.dual_value@W.T).ravel(),minlength=K)
    for si,(Lab,terms) in enumerate(specs):
        Zs[si]/=np.bincount(Lab.ravel(),minlength=Lab.max()+1)
    return prob.value, x.value, Zs
def verify(specs, Zs, nv, n, log=print):
    c=np.zeros(nv+1); c[1]+=n
    for (Lab,terms),Zl in zip(specs,Zs):
        Z=Zl[Lab]; Z=(Z+Z.T)/2; lam=np.linalg.eigvalsh(Z)
        eps=max(0.0,-lam.min())+1e-12*max(1,np.abs(lam).max())+1e-12
        Zs_=Z+eps*np.eye(Z.shape[0])
        for Mv,sg in terms: c+=sg*np.bincount(Mv.ravel(),weights=Zs_.ravel(),minlength=nv+1)
    c=c[:nv]; b=c[0]+np.clip(c[1:],0,None).sum()
    log(f'certificate: alpha <= {b}  (c0={c[0]}, slack={np.clip(c[1:],0,None).sum()})'); return b
def verify2(specs, Zs, nv, n, log=print):
    """Sharper Lagrangian bound using 0 <= y_v <= y_1 for every set variable v>=2."""
    c=np.zeros(nv+1); c[1]+=n
    for (Lab,terms),Zl in zip(specs,Zs):
        Z=Zl[Lab]; Z=(Z+Z.T)/2; lam=np.linalg.eigvalsh(Z)
        eps=max(0.0,-lam.min())+1e-12*max(1,np.abs(lam).max())+1e-12
        Zp=Z+eps*np.eye(Z.shape[0])
        for Mv,sg in terms: c+=sg*np.bincount(Mv.ravel(),weights=Zp.ravel(),minlength=nv+1)
    c=c[:nv]; P=np.clip(c[2:],0,None).sum(); den=n-c[1]-P
    b=n*c[0]/den if den>0 else np.inf
    log(f'certificate(v2): alpha <= {b}  (c0={c[0]}, c1={c[1]}, P={P})'); return b
def coeffs(specs, Zs, nv, n):
    c=np.zeros(nv+1); c[1]+=n
    for (Lab,terms),Zl in zip(specs,Zs):
        Z=Zl[Lab]; Z=(Z+Z.T)/2; lam=np.linalg.eigvalsh(Z)
        eps=max(0.0,-lam.min())+1e-12*max(1,np.abs(lam).max())+1e-12
        Zp=Z+eps*np.eye(Z.shape[0])
        for Mv,sg in terms: c+=sg*np.bincount(Mv.ravel(),weights=Zp.ravel(),minlength=nv+1)
    return c[:nv]
def pushdown(c, subs_list, n):
    """subs_list: list of (child_var_array, [parent_var_arrays]) levels, processed in order.
    Moves positive coefficient of a set variable onto subset variables (y_child <= y_parent)."""
    c=c.copy()
    for child,parents in subs_list:
        # unique child -> parents
        P=np.stack(parents,axis=1)
        _,first=np.unique(child,return_index=True)
        for idx in first:
            v=child[idx]
            if v<2 or v>=len(c) or c[v]<=0: continue
            for u in P[idx]:
                if u>=len(c) or u==v: continue
                if c[v]<=0: break
                cap=-c[u] if u>=2 else np.inf
                if u==1: c[1]+=c[v]; c[v]=0; break
                if cap<=0: continue
                t=min(cap,c[v]); c[u]+=t; c[v]-=t
    return c
def bound_from_c(c,n):
    P=np.clip(c[2:],0,None).sum(); den=n-c[1]-P
    return n*c[0]/den if den>0 else np.inf, P
