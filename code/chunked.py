import numpy as np, scipy.sparse as sp, scs, time, pickle, sys
sys.path.insert(0,'/tmp/j1/py'); import sdpgen
from sdpscs import svec_index
tag=sys.argv[1]; chunk=int(sys.argv[2]); total=int(sys.argv[3])
t0=time.time(); log=lambda s: print(f'[{time.time()-t0:.0f}s] {s}',flush=True)
specs,nv,n=pickle.load(open(f'/tmp/j1/{tag}_specs.pkl','rb'))
rows=[];cols=[];vals=[];b=[]
rows.append(np.array([0]));cols.append(np.array([0]));vals.append(np.array([1.0]));b.append(np.array([1.0]));r0=1
m=nv-1; idx=np.arange(1,nv)
rows.append(r0+np.arange(m));cols.append(idx);vals.append(-np.ones(m));b.append(np.zeros(m));r0+=m
rows.append(r0+np.arange(m));cols.append(idx);vals.append(np.ones(m));b.append(np.ones(m));r0+=m
psd=[];offs=[]
for Lab,terms in specs:
    N=Lab.shape[0]; I,J=svec_index(N); L=len(I); scale=np.where(I==J,1.0,np.sqrt(2)); offs.append(r0)
    for Mv,sg in terms:
        v=Mv[I,J]; keep=v<nv
        rows.append(r0+np.arange(L)[keep]); cols.append(v[keep]); vals.append(-sg*scale[keep])
    b.append(np.zeros(L)); r0+=L; psd.append(N)
A=sp.csc_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(r0,nv)); A.sum_duplicates()
c=np.zeros(nv); c[1]=-n
solver=scs.SCS(dict(A=A,b=np.concatenate(b),c=c),dict(z=1,l=2*m,s=psd),eps_abs=1e-7,eps_rel=1e-7,max_iters=chunk,verbose=False,acceleration_lookback=20)
log(f'setup A {A.shape} nnz {A.nnz}')
best=1e9; x=y=s=None; it=0
while it<total:
    sol=solver.solve() if x is None else solver.solve(warm_start=True,x=x,y=y,s=s)
    x,y,s=sol['x'],sol['y'],sol['s']; it+=sol['info']['iter']
    Zs=[]
    for (Lab,terms),o,N in zip(specs,offs,psd):
        I,J=svec_index(N); L=len(I); z=y[o:o+L]; sc=np.where(I==J,1.0,1/np.sqrt(2))
        Z=np.zeros((N,N)); Z[I,J]=z*sc; Z[J,I]=z*sc; K=Lab.max()+1
        Zs.append(np.bincount(Lab.ravel(),weights=Z.ravel(),minlength=K)/np.bincount(Lab.ravel(),minlength=K))
    bd=sdpgen.verify(specs,Zs,nv,n,log=lambda s_: None)
    log(f"iter {it} status {sol['info']['status']} pobj {-sol['info']['pobj']:.4f} dobj {-sol['info']['dobj']:.4f} certified {bd:.4f}")
    if bd<best:
        best=bd; pickle.dump(Zs,open(f'/tmp/j1/{tag}_bestZ.pkl','wb'),protocol=4)
    if sol['info']['status']=='solved': break
log(f'best certified {best}')
