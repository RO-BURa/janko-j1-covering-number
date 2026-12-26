"""Check the four-point SDP dual certificate showing alpha(G7) <= 345.
Usage: python3 verify_sdp4_G7.py DATA_DIR certs/sdp4_dual_G7.npz
Rebuilds, from the permutation data only: the association scheme on the 1045 subgroups 2^3:7:3,
the point-stabilizer orbitals, labels of J1-orbits of 2-, 3- and 4-sets, and the 7 moment matrices
(three for one fixed vertex 0, and four for each fixed pair {0,w}, w = representative of relation 1 and of
relation 4, both of valency 168).
For a stable set S, the J1-average of y(U)=[U subset S] is constant on J1-orbits of sets, vanishes on
sets containing an edge, satisfies 0 <= y(U) <= y({u}) = s, and makes every matrix PSD. With PSD Z_m:
   n*s <= c0 + c1*s + sum_{v>=2} c_v y_v.
A positive c_v on a set U is moved onto subsets W of U (y(U) <= y(W)) as long as their coefficient
stays <= 0, from 4-sets to 3-sets to 2-sets to s; the rest is bounded by y <= s. Then n*s <= c0 + (c1+P) s.
"""
import numpy as np, sys, re, os
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
D, cert = sys.argv[1], sys.argv[2]
def readlist(fn):
    s=open(fn).read().replace('\\\n','')
    s=re.sub(r'\[\s*(\d+)\s*\.\.\s*(\d+)\s*\]', lambda m: '['+','.join(map(str,range(int(m.group(1)),int(m.group(2))+1)))+']', s)
    return eval(s)
n=1045; N1=n+1
gens=[np.array(g)-1 for g in readlist(os.path.join(D,'gensH.txt'))]
S=np.array(readlist(os.path.join(D,'stab7.txt')))-1; C=np.array(readlist(os.path.join(D,'cosrep7.txt')))-1
N=n*n; idx=np.arange(N); a=idx//n; b=idx%n
r=np.concatenate([idx]*len(gens)); cc=np.concatenate([g[a]*n+g[b] for g in gens])
_,lab=connected_components(coo_matrix((np.ones(len(r)),(r,cc)),shape=(N,N)),directed=True,connection='weak')
lab=lab.reshape(n,n); order=list(dict.fromkeys(lab[0].tolist())); mp={x:i for i,x in enumerate(order)}
R=np.vectorize(mp.get)(lab); d=R.max()+1; k=np.bincount(R[0])
E=[(int(x)-1,int(y)-1) for x,y in re.findall(r'\[\s*(\d+),\s*(\d+)\s*\]', open(os.path.join(D,'g7.txt')).read().replace('\\\n',''))]
er=set(int(R[x,y]) for x,y in E); assert len(er)==1; edge=er.pop()
for g in list(S)+list(C): assert (R[np.ix_(g,g)]==R).all()
assert len(S)==168 and all(g[0]==0 for g in S) and all(C[i][i]==0 for i in range(n))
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
L2all=np.zeros((d,n,n),dtype=np.int64)
for q in range(1,d):
    if q==edge: continue
    St=S[S[:,wrep[q]]==wrep[q]]; bst=np.full((n,n),n*n,dtype=np.int64)
    for h in St: x1,x2=h[I],h[J]; bst=np.minimum(bst,np.minimum(x1,x2)*n+np.maximum(x1,x2))
    L2all[q]=bst
NN=n*n
def quadkey(*syms):
    bq=None
    for x in range(4):
        for y in range(4):
            if x==y: continue
            rest=[syms[z] for z in range(4) if z not in (x,y)]; A_,B_=syms[x],syms[y]
            p=C[A_,B_]; gc=H[p,C[A_,rest[0]]]; gd=H[p,C[A_,rest[1]]]; q=R[A_,B_]
            key=q*NN+L2all[q,gc,gd]; bq=key if bq is None else np.minimum(bq,key)
    return bq
BIGT=100; BIGQ=100+T.max()+1
def setvar(elems):
    E_=np.sort(np.stack(elems,axis=-1),axis=-1); m=E_.shape[-1]
    for kk in range(m-1,0,-1): E_[...,kk]=np.where(E_[...,kk]==E_[...,kk-1],-1,E_[...,kk])
    E_=np.sort(E_,axis=-1); size=(E_>=0).sum(-1); code=np.full(size.shape,-1,dtype=np.int64); bad=np.zeros(size.shape,bool)
    for x in range(m):
        for y in range(x+1,m):
            ok=(E_[...,x]>=0)&(E_[...,y]>=0); bad|=ok&(R[np.maximum(E_[...,x],0),np.maximum(E_[...,y],0)]==edge)
    code[size==0]=0; code[size==1]=1
    s2=size==2; e=E_[s2]; code[s2]=10+R[e[:,-2],e[:,-1]]
    if m>=3: s3=size==3; e=E_[s3]; code[s3]=BIGT+T[C[e[:,-3],e[:,-2]],C[e[:,-3],e[:,-1]]]
    if m>=4:
        s4=size==4; e=E_[s4]
        if len(e): code[s4]=BIGQ+quadkey(e[:,0],e[:,1],e[:,2],e[:,3])
    code[bad]=-1; return code
P_=np.arange(N1)-1; PP,QQ=np.meshgrid(P_,P_,indexing='ij')
basemat=lambda base: setvar([np.full(PP.shape,bb) for bb in base]+[PP,QQ])
types=[1,4]; assert all(k[t]==168 for t in types)
mats={(): basemat(()), (0,): basemat((0,))}
for t in types:
    w=wrep[t]; mats[(w,)]=basemat((w,)); mats[(0,w)]=basemat((0,w))
allc=np.unique(np.concatenate([M.ravel() for M in mats.values()])); allc=allc[allc>=0]; assert allc[0]==0 and allc[1]==1
nv=len(allc); NONE=nv
A={kk:np.where(M>=0,np.searchsorted(allc,np.maximum(M,0)),NONE) for kk,M in mats.items()}
def labfull(L):
    LL=np.zeros((N1,N1),dtype=np.int64); m=L.max()+1
    LL[1:,1:]=L; LL[0,1:]=m+L[0]; LL[1:,0]=2*m+L[0]; LL[0,0]=3*m
    _,LL=np.unique(LL,return_inverse=True); return LL.reshape(N1,N1)
Lab0=labfull(pl); a0,ae=A[(0,)],A[()]
specs=[(Lab0,[(a0,1)]),(Lab0,[(ae,1),(a0,-1)]),(Lab0,[(ae,1)])]
for t in types:
    w=wrep[t]; St=S[S[:,w]==w]; bst=I*n+J
    for h in St: bst=np.minimum(bst,h[I]*n+h[J])
    _,Lr=np.unique(bst,return_inverse=True); Lr=labfull(Lr.reshape(n,n))
    a00,aw=A[(0,w)],A[(w,)]
    specs+=[(Lr,[(a00,1)]),(Lr,[(a0,1),(a00,-1)]),(Lr,[(aw,1),(a00,-1)]),(Lr,[(ae,1),(a0,-1),(aw,-1),(a00,1)])]
Zc=np.load(cert); Zs=[Zc[f'arr_{i}'].astype(np.float64) for i in range(len(specs))]
print('variables',nv-1,'matrices',len(specs))
c=np.zeros(nv+1); c[1]+=n
for (Lab,terms),Zl in zip(specs,Zs):
    assert Zl.shape==(Lab.max()+1,)
    Z=Zl[Lab]; Z=(Z+Z.T)/2; lam=np.linalg.eigvalsh(Z)
    eps=max(0.0,-lam.min())+1e-12*max(1,np.abs(lam).max())+1e-12
    Zp=Z+eps*np.eye(N1)
    for Mv,sg in terms: c+=sg*np.bincount(Mv.ravel(),weights=Zp.ravel(),minlength=nv+1)
c=c[:nv]
print('before moving: P =',np.clip(c[2:],0,None).sum())
Ii,Jj=np.meshgrid(np.arange(1,N1),np.arange(1,N1),indexing='ij')
levels=[]
for t in types:
    w=wrep[t]; a00,aw=A[(0,w)],A[(w,)]
    levels.append((a00[1:,1:].ravel(),[a00[Ii,0].ravel(),a00[0,Jj].ravel(),a0[Ii,Jj].ravel(),aw[Ii,Jj].ravel()]))
for t in types:
    w=wrep[t]; aw=A[(w,)]
    levels.append((aw[1:,1:].ravel(),[aw[Ii,0].ravel(),aw[0,Jj].ravel(),ae[Ii,Jj].ravel()]))
levels.append((a0[1:,1:].ravel(),[a0[Ii,0].ravel(),a0[0,Jj].ravel(),ae[Ii,Jj].ravel()]))
levels.append((ae[1:,1:].ravel(),[np.ones(Ii.size,dtype=np.int64)]))
for child,parents in levels:   # every parent set is a subset of the child set (same matrix entry)
    Pm=np.stack(parents,axis=1); _,first=np.unique(child,return_index=True)
    for ix in first:
        v=child[ix]
        if v<2 or v>=nv or c[v]<=0: continue
        for u in Pm[ix]:
            if u>=nv or u==v or c[v]<=0: continue
            if u==1: c[1]+=c[v]; c[v]=0; break
            if c[u]<0: tt=min(-c[u],c[v]); c[u]+=tt; c[v]-=tt
Pp=np.clip(c[2:],0,None).sum(); den=n-c[1]-Pp; assert den>0
print('after moving: P =',Pp)
bound=n*c[0]/den
print(f'alpha(G7) <= {bound:.6f}  ->  alpha <= {int(np.floor(bound+1e-9))},  tau >= {n-int(np.floor(bound+1e-9))}')
