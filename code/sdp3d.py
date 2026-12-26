import numpy as np, sys, cvxpy as cp, time
which=sys.argv[1]
R=np.load(f'/tmp/j1/R{which}.npy'); lab=np.load(f'/tmp/j1/lab{which}.npy'); T=np.load(f'/tmp/j1/T2_{which}.npy')
n=R.shape[0]; d=R.max()+1; edge=4 if which=='11' else 10; N1=n+1
K0=lab.max()+1
Lab=np.zeros((N1,N1),dtype=np.int64); Lab[1:,1:]=lab; Lab[0,1:]=K0+lab[0]; Lab[1:,0]=2*K0+lab[0]; Lab[0,0]=3*K0
_,Lab=np.unique(Lab,return_inverse=True); Lab=Lab.reshape(N1,N1); K=Lab.max()+1
t0=time.time()
# ---- blocks via cyclic subspaces
rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 0)
r=rng.standard_normal(K); A=r[Lab]; A=A+A.T
w,V=np.linalg.eigh(A)
spaces=[]; i=0
while i<N1:
    j=i
    while j+1<N1 and abs(w[j+1]-w[i])<1e-8*max(1,abs(w[i])): j+=1
    spaces.append(V[:,i:j+1]); i=j+1
flatL=Lab.ravel(); P=np.repeat(np.arange(N1),N1); Q=np.tile(np.arange(N1),N1)
def cyc(u):
    M1=np.bincount(flatL*N1+P, weights=u[Q], minlength=K*N1).reshape(K,N1)   # (C_k u)_p
    M2=np.bincount(flatL*N1+Q, weights=u[P], minlength=K*N1).reshape(K,N1)   # (C_k^T u)_q
    S=np.concatenate([M1,M2]).T
    U,sv,_=np.linalg.svd(S,full_matrices=False); rk=(sv>1e-9*sv[0]).sum(); return U[:,:rk]
Ws=[]; covered=[False]*len(spaces)
for si,Vs in enumerate(spaces):
    if covered[si]: continue
    u=Vs@rng.standard_normal(Vs.shape[1]); W=cyc(u); Ws.append(W)
    for sj,V2 in enumerate(spaces):
        if not covered[sj] and np.linalg.norm(W.T@V2)>1e-6: covered[sj]=True
print('eigenspaces',len(spaces),'blocks',sorted(W.shape[1] for W in Ws),'time',round(time.time()-t0,1),flush=True)
# ---- variables
prel=[q for q in range(1,d) if q!=edge]; pid={q:2+i for i,q in enumerate(prel)}
mask=(np.arange(n)[:,None]!=np.arange(n)[None,:]); mask[0,:]=False; mask[:,0]=False
tl=np.unique(T[mask]); bad=set()
for t in tl:
    i,j=np.argwhere((T==t)&mask)[0]
    if edge in (R[0,i],R[0,j],R[i,j]): bad.add(t)
tgood=[t for t in tl if t not in bad]; tid={t:2+len(prel)+k for k,t in enumerate(tgood)}
nv=2+len(prel)+len(tgood); print('vars',nv,flush=True)
NONE=nv  # dummy index (zero)
pairvar=np.array([1]+[NONE if q==edge else pid[q] for q in range(1,d)])
# entry variable maps: y0[p,q] (prob 0,i,j in S), yy[p,q] (prob i,j) for p,q in 0..N1-1 (0=empty)
y0=np.full((N1,N1),NONE); yy=np.full((N1,N1),NONE)
tv=np.full(T.max()+1,NONE); 
for t,k in tid.items(): tv[t]=k
y0[1:,1:]=tv[T]
# fix repeated cases: i==j or i==0 or j==0 => pair var of the 2-set
for i in range(n):
    y0[1+i,1+i]=pairvar[R[0,i]]; y0[1,1+i]=pairvar[R[0,i]]; y0[1+i,1]=pairvar[R[0,i]]
y0[0,1:]=pairvar[R[0]]; y0[1:,0]=pairvar[R[0]]; y0[0,0]=1
yy[1:,1:]=pairvar[R]; yy[0,1:]=1; yy[1:,0]=1; yy[0,0]=0  # 0 -> const index 0
# M0 = y0 ; M1 = yy - y0 ; M2 = yy  (const var index 0 = 1)
def blockcoef(W, terms):
    r=W.shape[1]; G=np.zeros((nv+1,r,r))
    for a in range(r):
        for b in range(a,r):
            wt=(W[:,a][:,None]*W[:,b][None,:]).ravel()
            acc=np.zeros(nv+1)
            for (Mv,sg) in terms: acc+=sg*np.bincount(Mv.ravel(),weights=wt,minlength=nv+1)
            G[:,a,b]=acc; G[:,b,a]=acc
    return G[:nv]
x=cp.Variable(nv); cons=[x[0]==1,x[1:]>=0]; blkinfo=[]
TER=[[(y0,1)],[(yy,1),(y0,-1)],[(yy,1)]]
for m,terms in enumerate(TER):
    for W in Ws:
        G=blockcoef(W,terms); r=W.shape[1]
        nz=[v for v in range(nv) if np.abs(G[v]).max()>1e-12]
        Mb=sum(x[v]*G[v] for v in nz)
        cons.append(Mb>>0); blkinfo.append((m,W))
print('built',round(time.time()-t0,1),flush=True)
prob=cp.Problem(cp.Maximize(n*x[1]),cons); prob.solve(solver='CLARABEL')
print(prob.status, prob.value, round(time.time()-t0,1), flush=True)
np.save(f'/tmp/j1/sdp3c_{which}_x.npy',x.value)
# dual matrices mapped to full size and projected onto the algebra (label averages)
cnt=np.bincount(Lab.ravel(),minlength=K)
Zlab=np.zeros((3,K))
for c,(m,W) in zip(cons[2:],blkinfo):
    Zb=c.dual_value; Zf=W@Zb@W.T
    Zlab[m]+=np.bincount(Lab.ravel(),weights=Zf.ravel(),minlength=K)
Zlab/=cnt
np.savez(f'/tmp/j1/cert3_{which}.npz',Zlab=Zlab,Lab=Lab,y0=y0,yy=yy,nv=nv,n=n)
# primal full-matrix PSD check
xv=np.append(x.value,0.0)
for m,terms in enumerate(TER):
    Mf=sum(sg*xv[Mv] for Mv,sg in terms)
    print('primal block',m,'min eig full',np.linalg.eigvalsh((Mf+Mf.T)/2).min(),flush=True)
