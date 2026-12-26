import numpy as np, sys, itertools, time
sys.path.insert(0,'/tmp/j1/py'); from triple2 import readperms; import sdpgen
which='11'; R=np.load('/tmp/j1/R11.npy'); n=266; edge=4; d=5; N1=n+1
S=readperms('/tmp/j1/stab11.txt'); C=readperms('/tmp/j1/cosrep11.txt'); T=np.load('/tmp/j1/T2_11.npy'); lab=np.load('/tmp/j1/lab11.npy')
t0=time.time()
wrep={r:int(np.where(R[0]==r)[0][0]) for r in range(1,d)}
H=np.zeros((n,n),dtype=np.int64)  # H[p] in Stab(0) maps p -> wrep[R0p]
for p in range(1,n):
    t=wrep[R[0,p]]; H[p]=S[np.where(S[:,p]==t)[0][0]]
H[0]=np.arange(n)
# group element mapping ordered pair (a,b) -> (0, w_r)
def gmap(a,b):
    g=C[a]; h=H[g[b]]; return h[g]
stab2={r:S[S[:,wrep[r]]==wrep[r]] for r in range(1,d) if r!=edge}
# Stab(0,w) orbits on unordered pairs {i,j}
L2={}
for r,St in stab2.items():
    I,J=np.meshgrid(np.arange(n),np.arange(n),indexing='ij')
    best=np.full((n,n),n*n,dtype=np.int64)
    for h in St:
        a,b=h[I],h[J]; code=np.minimum(a,b)*n+np.maximum(a,b); best=np.minimum(best,code)
    L2[r]=best
print('stab2 sizes',{r:len(v) for r,v in stab2.items()},flush=True)
def quad_id(Q):
    best=None
    for a,b in itertools.permutations(Q,2):
        r=R[a,b]
        g=gmap(a,b); c,dd=[g[q] for q in Q if q!=a and q!=b]
        key=(r,int(L2[r][c,dd])); best=key if best is None or key<best else best
    return best
def triple_id(a,b,c):
    g=C[a]; return int(T[g[b],g[c]])
# variables
var={}; 
def V(key):
    if key not in var: var[key]=len(var)+1   # 0 is const
    return var[key]
def yset(U):
    U=sorted(set(U))
    for a,b in itertools.combinations(U,2):
        if R[a,b]==edge: return None
    if len(U)==0: return 0
    if len(U)==1: return V(('s',))
    if len(U)==2: return V(('p',int(R[U[0],U[1]])))
    if len(U)==3: return V(('t',triple_id(*U)))
    return V(('q',)+quad_id(U))
specs=[]
def setmat(base):
    M=np.empty((N1,N1),dtype=object)
    for p in range(N1):
        for q in range(p,N1):
            U=list(base)+([p-1] if p>0 else [])+([q-1] if q>0 else [])
            M[p,q]=M[q,p]=yset(U)
    return M
mats={}
for base in [(),(0,)]: mats[base]=setmat(base); print('built',base,time.time()-t0,flush=True)
for r in stab2:
    w=wrep[r]
    for base in [(w,),(0,w)]: mats[base]=setmat(base); print('built',base,time.time()-t0,flush=True)
nv=len(var)+1; NONE=nv
def arr(M): return np.array([[NONE if v is None else v for v in row] for row in M],dtype=np.int64)
A={k:arr(M) for k,M in mats.items()}
print('vars',nv,{t:sum(1 for k in var if k[0]==t) for t in 'sptq'},flush=True)
# symmetry labels
K0=lab.max()+1
def labfull(L):
    LL=np.zeros((N1,N1),dtype=np.int64); m=L.max()+1
    LL[1:,1:]=L; LL[0,1:]=m+L[0]; LL[1:,0]=2*m+L[0]; LL[0,0]=3*m
    _,LL=np.unique(LL,return_inverse=True); return LL.reshape(N1,N1)
Lab0=labfull(lab)
I,J=np.meshgrid(np.arange(n),np.arange(n),indexing='ij')
specs.append((Lab0,[(A[(0,)],1)]))
specs.append((Lab0,[(A[()],1),(A[(0,)],-1)]))
specs.append((Lab0,[(A[()],1)]))
for r,St in stab2.items():
    w=wrep[r]
    best=np.full((n,n),n*n,dtype=np.int64)
    for h in St: best=np.minimum(best,h[I]*n+h[J])
    _,Lr=np.unique(best,return_inverse=True); Lr=labfull(Lr.reshape(n,n))
    a00,a0,aw,ae=A[(0,w)],A[(0,)],A[(w,)],A[()]
    specs.append((Lr,[(a00,1)]))
    specs.append((Lr,[(a0,1),(a00,-1)]))
    specs.append((Lr,[(aw,1),(a00,-1)]))
    specs.append((Lr,[(ae,1),(a0,-1),(aw,-1),(a00,1)]))
print('specs',len(specs),time.time()-t0,flush=True)
import pickle; pickle.dump((specs,nv,n),open('/tmp/j1/quad11_specs.pkl','wb'))
val,x,Zs=sdpgen.solve(specs,nv,n,'quad11',log=lambda s: print(s,flush=True))
np.save('/tmp/j1/quad11_x.npy',x); pickle.dump(Zs,open('/tmp/j1/quad11_Z.pkl','wb'))
sdpgen.verify(specs,Zs,nv,n,log=lambda s: print(s,flush=True))
