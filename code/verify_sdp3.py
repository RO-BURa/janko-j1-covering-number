"""Check the three-point SDP dual certificate for alpha(G7) or alpha(G11).
Usage: python3 verify_sdp3.py 7|11 DATA_DIR CERT.npy
Rebuilds the association scheme, the point-stabilizer orbitals and the 3-set orbit labels
from the permutation data, then checks the Lagrangian bound
   n*y(v) <= c0 + sum_{v>=1} max(c_v,0)   (0 <= y <= 1)
for the PSD matrices Z (given as orbital averages; group averaging keeps them PSD).
"""
import numpy as np, sys, re, os
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
which, D, cert = sys.argv[1], sys.argv[2], sys.argv[3]
def readlist(fn):
    s=open(fn).read().replace('\\\n','')
    s=re.sub(r'\[\s*(\d+)\s*\.\.\s*(\d+)\s*\]', lambda m: '['+','.join(map(str,range(int(m.group(1)),int(m.group(2))+1)))+']', s)
    return eval(s)
n = 266 if which=='11' else 1045
gens=[np.array(g)-1 for g in readlist(os.path.join(D, 'gensL.txt' if which=='11' else 'gensH.txt'))]
S=np.array(readlist(os.path.join(D,f'stab{which}.txt')))-1; C=np.array(readlist(os.path.join(D,f'cosrep{which}.txt')))-1
# 1. scheme: orbits of J1 on ordered pairs
N=n*n; idx=np.arange(N); a=idx//n; b=idx%n
r=np.concatenate([idx]*len(gens)); cc=np.concatenate([g[a]*n+g[b] for g in gens])
_,lab=connected_components(coo_matrix((np.ones(len(r)),(r,cc)),shape=(N,N)),directed=True,connection='weak')
lab=lab.reshape(n,n); order=list(dict.fromkeys(lab[0].tolist())); mp={x:i for i,x in enumerate(order)}
R=np.vectorize(mp.get)(lab); d=R.max()+1; k=np.bincount(R[0])
assert (R==R.T).all()
# graph edges from the subgroup data must be one relation
E=[(int(x)-1,int(y)-1) for x,y in re.findall(r'\[\s*(\d+),\s*(\d+)\s*\]', open(os.path.join(D,f'g{which}.txt')).read().replace('\\\n',''))]
er=set(int(R[x,y]) for x,y in E); assert len(er)==1; edge=er.pop(); assert len(E)==n*k[edge]//2
print('scheme rank',d,'valencies',k.tolist(),'edge relation valency',k[edge])
# 2. stabilizer / coset representatives are automorphisms
for g in list(S)+list(C): assert (R[np.ix_(g,g)]==R).all()
assert all(g[0]==0 for g in S) and all(C[i][i]==0 for i in range(n))
# 3. Stab(0)-orbits on ordered pairs, and 3-set labels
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
        x,y=f(q),f(int(t))
        if x!=y: par[x]=y
T=np.vectorize(f)(pl)
N1=n+1; Lab=np.zeros((N1,N1),dtype=np.int64); Lab[1:,1:]=pl; Lab[0,1:]=K0+pl[0]; Lab[1:,0]=2*K0+pl[0]; Lab[0,0]=3*K0
_,Lab=np.unique(Lab,return_inverse=True); Lab=Lab.reshape(N1,N1); K=Lab.max()+1
# 4. variable maps (same convention as the solver)
prel=[q for q in range(1,d) if q!=edge]; pid={q:2+i for i,q in enumerate(prel)}
mask=(I!=J)&(I>0)&(J>0); tl=np.unique(T[mask]); bad=set()
for t in tl:
    i,j=np.argwhere((T==t)&mask)[0]
    if edge in (R[0,i],R[0,j],R[i,j]): bad.add(t)
tgood=[t for t in tl if t not in bad]; tid={t:2+len(prel)+q for q,t in enumerate(tgood)}
nv=2+len(prel)+len(tgood); NONE=nv
pairvar=np.array([1]+[NONE if q==edge else pid[q] for q in range(1,d)])
tv=np.full(T.max()+1,NONE)
for t,q in tid.items(): tv[t]=q
y0=np.full((N1,N1),NONE); yy=np.full((N1,N1),NONE); y0[1:,1:]=tv[T]
for i in range(n): y0[1+i,1+i]=pairvar[R[0,i]]; y0[1,1+i]=pairvar[R[0,i]]; y0[1+i,1]=pairvar[R[0,i]]
y0[0,1:]=pairvar[R[0]]; y0[1:,0]=pairvar[R[0]]; y0[0,0]=1
yy[1:,1:]=pairvar[R]; yy[0,1:]=1; yy[1:,0]=1; yy[0,0]=0
TER=[[(y0,1)],[(yy,1),(y0,-1)],[(yy,1)]]
Zlab=np.load(cert); assert Zlab.shape==(3,K), (Zlab.shape,K)
c=np.zeros(nv+1); c[1]+=n
for m,terms in enumerate(TER):
    Z=Zlab[m][Lab]; Z=(Z+Z.T)/2; lam=np.linalg.eigvalsh(Z)
    eps=max(0.0,-lam.min())+1e-12*max(1,np.abs(lam).max())+1e-12
    Zs=Z+eps*np.eye(N1)
    for Mv,sg in terms: c+=sg*np.bincount(Mv.ravel(),weights=Zs.ravel(),minlength=nv+1)
c=c[:nv]; bound=c[0]+np.clip(c[1:],0,None).sum()
print(f'alpha(G{which}) <= {bound:.6f}  ->  alpha <= {int(np.floor(bound+1e-9))},  tau >= {n-int(np.floor(bound+1e-9))}')
