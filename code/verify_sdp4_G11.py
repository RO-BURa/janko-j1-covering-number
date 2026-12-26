"""Check the four-point SDP dual certificate showing alpha(G11) <= 70.
Usage: python3 verify_sdp4_G11.py DATA_DIR certs/sdp4_dual_G11.npz
Everything (scheme, stabilizer orbits, labels of 2-, 3- and 4-subsets up to J1, the
15 moment matrices and their symmetry labels) is rebuilt from the permutation data.
For a stable set S, average over J1 of the moment vector y(U)=[U subset S] gives y
constant on J1-orbits of sets, y(U)=0 if U contains an edge, 0<=y<=1, and every
matrix below is PSD. The certificate gives PSD matrices Z_m with
   266*y(v) <= c0 + sum_{v>=1} max(c_v,0)  for all such y.
"""
import numpy as np, sys, re, os, itertools
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
D, cert = sys.argv[1], sys.argv[2]
def readlist(fn):
    s=open(fn).read().replace('\\\n','')
    s=re.sub(r'\[\s*(\d+)\s*\.\.\s*(\d+)\s*\]', lambda m: '['+','.join(map(str,range(int(m.group(1)),int(m.group(2))+1)))+']', s)
    return eval(s)
n=266; N1=n+1
gens=[np.array(g)-1 for g in readlist(os.path.join(D,'gensL.txt'))]
S=np.array(readlist(os.path.join(D,'stab11.txt')))-1; C=np.array(readlist(os.path.join(D,'cosrep11.txt')))-1
# scheme
N=n*n; idx=np.arange(N); a=idx//n; b=idx%n
r=np.concatenate([idx]*len(gens)); cc=np.concatenate([g[a]*n+g[b] for g in gens])
_,lab=connected_components(coo_matrix((np.ones(len(r)),(r,cc)),shape=(N,N)),directed=True,connection='weak')
lab=lab.reshape(n,n); order=list(dict.fromkeys(lab[0].tolist())); mp={x:i for i,x in enumerate(order)}
R=np.vectorize(mp.get)(lab); d=R.max()+1
E=[(int(x)-1,int(y)-1) for x,y in re.findall(r'\[\s*(\d+),\s*(\d+)\s*\]', open(os.path.join(D,'g11.txt')).read().replace('\\\n',''))]
er=set(int(R[x,y]) for x,y in E); assert len(er)==1; edge=er.pop()
for g in list(S)+list(C): assert (R[np.ix_(g,g)]==R).all()
assert len(S)==660 and all(g[0]==0 for g in S) and all(C[i][i]==0 for i in range(n))
# Stab(0) orbits on ordered pairs, 3-set labels (sets {0,i,j})
I,J=np.meshgrid(np.arange(n),np.arange(n),indexing='ij'); best=I*n+J
for g in S: best=np.minimum(best,g[I]*n+g[J])
_,pl=np.unique(best,return_inverse=True); pl=pl.reshape(n,n); K0=pl.max()+1
par=list(range(K0))
def f(x):
    while par[x]!=x: par[x]=par[par[x]]; x=par[x]
    return x
for q in range(K0):
    i,j=np.argwhere(pl==q)[0]
    for t in (pl[j,i], pl[C[i][0],C[i][j]], pl[C[j][0],C[j][i]]):
        x_,y_=f(q),f(int(t))
        if x_!=y_: par[x_]=y_
T=np.vectorize(f)(pl)
wrep={q:int(np.where(R[0]==q)[0][0]) for q in range(1,d)}
H=np.zeros((n,n),dtype=np.int64); H[0]=np.arange(n)
for p in range(1,n): H[p]=S[np.where(S[:,p]==wrep[R[0,p]])[0][0]]
def gmap(a,b): g=C[a]; return H[g[b]][g]
stab2={q:S[S[:,wrep[q]]==wrep[q]] for q in range(1,d) if q!=edge}
L2={}
for q,St in stab2.items():
    bst=np.full((n,n),n*n,dtype=np.int64)
    for h in St: x1,x2=h[I],h[J]; bst=np.minimum(bst,np.minimum(x1,x2)*n+np.maximum(x1,x2))
    L2[q]=bst
def quad_id(Q):
    bq=None
    for a_,b_ in itertools.permutations(Q,2):
        g=gmap(a_,b_); c1,c2=[g[t] for t in Q if t!=a_ and t!=b_]
        key=(int(R[a_,b_]),int(L2[R[a_,b_]][c1,c2])); bq=key if bq is None or key<bq else bq
    return bq
var={}
def V(key):
    if key not in var: var[key]=len(var)+1
    return var[key]
def yset(U):
    U=sorted(set(U))
    for a_,b_ in itertools.combinations(U,2):
        if R[a_,b_]==edge: return None
    if len(U)==0: return 0
    if len(U)==1: return V(('s',))
    if len(U)==2: return V(('p',int(R[U[0],U[1]])))
    if len(U)==3: g=C[U[0]]; return V(('t',int(T[g[U[1]],g[U[2]]])))
    return V(('q',)+quad_id(U))
def setmat(base):
    M=np.empty((N1,N1),dtype=object)
    for p in range(N1):
        for q in range(p,N1):
            M[p,q]=M[q,p]=yset(list(base)+([p-1] if p>0 else [])+([q-1] if q>0 else []))
    return M
mats={base:setmat(base) for base in [(),(0,)]}
for q in stab2:
    for base in [(wrep[q],),(0,wrep[q])]: mats[base]=setmat(base)
nv=len(var)+1; NONE=nv
A={k:np.array([[NONE if v is None else v for v in row] for row in M],dtype=np.int64) for k,M in mats.items()}
assert V(('s',))==1
def labfull(L):
    LL=np.zeros((N1,N1),dtype=np.int64); m=L.max()+1
    LL[1:,1:]=L; LL[0,1:]=m+L[0]; LL[1:,0]=2*m+L[0]; LL[0,0]=3*m
    _,LL=np.unique(LL,return_inverse=True); return LL.reshape(N1,N1)
Lab0=labfull(pl)
specs=[(Lab0,[(A[(0,)],1)]),(Lab0,[(A[()],1),(A[(0,)],-1)]),(Lab0,[(A[()],1)])]
for q,St in stab2.items():
    w=wrep[q]; bst=np.full((n,n),n*n,dtype=np.int64)
    for h in St: bst=np.minimum(bst,h[I]*n+h[J])
    _,Lr=np.unique(bst,return_inverse=True); Lr=labfull(Lr.reshape(n,n))
    a00,a0,aw,ae=A[(0,w)],A[(0,)],A[(w,)],A[()]
    specs+= [(Lr,[(a00,1)]),(Lr,[(a0,1),(a00,-1)]),(Lr,[(aw,1),(a00,-1)]),(Lr,[(ae,1),(a0,-1),(aw,-1),(a00,1)])]
Zc=np.load(cert); Zs=[Zc[f'arr_{i}'] for i in range(len(specs))]
print('variables',nv-1,'(pairs/triples/4-sets:',{t:sum(1 for k in var if k[0]==t) for t in 'ptq'},') matrices',len(specs))
c=np.zeros(nv+1); c[1]+=n
for (Lab,terms),Zl in zip(specs,Zs):
    assert Zl.shape==(Lab.max()+1,)
    Z=Zl[Lab]; Z=(Z+Z.T)/2; lam=np.linalg.eigvalsh(Z)
    eps=max(0.0,-lam.min())+1e-12*max(1,np.abs(lam).max())+1e-12
    Zp=Z+eps*np.eye(N1)
    for Mv,sg in terms: c+=sg*np.bincount(Mv.ravel(),weights=Zp.ravel(),minlength=nv+1)
c=c[:nv]; bound=c[0]+np.clip(c[1:],0,None).sum()
print(f'alpha(G11) <= {bound:.6f}  ->  alpha <= {int(np.floor(bound+1e-9))},  tau >= {n-int(np.floor(bound+1e-9))}')
