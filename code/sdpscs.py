import numpy as np, scipy.sparse as sp, scs, time
def svec_index(N):
    I,J=np.tril_indices(N)  # row-major lower; SCS wants column-major lower triangle
    # column-major order of lower triangle: for j, i>=j
    J2,I2=np.triu_indices(N)  # (J2<=I2) row-major upper of transpose = column-major lower
    return I2,J2
def solve(specs, nv, n, eps=1e-7, max_iters=100000, log=print, warm=None):
    t0=time.time(); rows=[];cols=[];vals=[]; b=[]; r0=0
    # zero cone: x0 = 1
    rows.append(np.array([0])); cols.append(np.array([0])); vals.append(np.array([1.0])); b.append(np.array([1.0])); r0=1
    # nonneg: -x_v <= 0 ; x_v <= 1
    m=nv-1; idx=np.arange(1,nv)
    rows.append(r0+np.arange(m)); cols.append(idx); vals.append(-np.ones(m)); b.append(np.zeros(m)); r0+=m
    rows.append(r0+np.arange(m)); cols.append(idx); vals.append(np.ones(m)); b.append(np.ones(m)); r0+=m
    psd=[]; offs=[]
    for Lab,terms in specs:
        N=Lab.shape[0]; I,J=svec_index(N); L=len(I); scale=np.where(I==J,1.0,np.sqrt(2))
        offs.append(r0)
        for Mv,sg in terms:
            v=Mv[I,J]; keep=v<nv
            rows.append(r0+np.arange(L)[keep]); cols.append(v[keep]); vals.append(-sg*scale[keep])
        b.append(np.zeros(L)); r0+=L; psd.append(N)
    A=sp.csc_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(r0,nv))
    A.sum_duplicates()
    c=np.zeros(nv); c[1]=-n
    data=dict(A=A,b=np.concatenate(b),c=c); cone=dict(z=1,l=2*m,s=psd)
    log(f'A {A.shape} nnz {A.nnz} t={time.time()-t0:.0f}')
    solver=scs.SCS(data,cone,eps_abs=eps,eps_rel=eps,max_iters=max_iters,verbose=False,acceleration_lookback=20)
    sol=solver.solve(warm_start=warm is not None, **({} if warm is None else warm))
    log(f"{sol['info']['status']} obj {-sol['info']['pobj']} dual {-sol['info']['dobj']} iters {sol['info']['iter']} t={time.time()-t0:.0f}")
    y=sol['y']; Zs=[]
    for (Lab,terms),o,N in zip(specs,offs,psd):
        I,J=svec_index(N); L=len(I); z=y[o:o+L]; scale=np.where(I==J,1.0,1/np.sqrt(2))
        Z=np.zeros((N,N)); Z[I,J]=z*scale; Z[J,I]=z*scale
        K=Lab.max()+1; Zs.append(np.bincount(Lab.ravel(),weights=Z.ravel(),minlength=K)/np.bincount(Lab.ravel(),minlength=K))
    return -sol['info']['pobj'], sol['x'], Zs, sol
