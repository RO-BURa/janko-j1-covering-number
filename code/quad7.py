import numpy as np, sys, time, pickle
sys.path.insert(0,'/tmp/j1/py'); from triple2 import readperms
t0=time.time(); log=lambda s: print(f'[{time.time()-t0:.0f}s] {s}',flush=True)
which=sys.argv[1]; types=[int(t) for t in sys.argv[2].split(',')]
R=np.load(f'/tmp/j1/R{which}.npy'); n=R.shape[0]; d=R.max()+1; N1=n+1
edge=4 if which=='11' else 10
S=readperms(f'/tmp/j1/stab{which}.txt'); C=readperms(f'/tmp/j1/cosrep{which}.txt'); T=np.load(f'/tmp/j1/T2_{which}.npy'); lab=np.load(f'/tmp/j1/lab{which}.npy')
wrep={q:int(np.where(R[0]==q)[0][0]) for q in range(1,d)}
H=np.zeros((n,n),dtype=np.int64); H[0]=np.arange(n)
for p in range(1,n): H[p]=S[np.where(S[:,p]==wrep[R[0,p]])[0][0]]
I,J=np.meshgrid(np.arange(n),np.arange(n),indexing='ij')
L2all=np.zeros((d,n,n),dtype=np.int64)
for q in range(1,d):
    if q==edge: continue
    St=S[S[:,wrep[q]]==wrep[q]]; bst=np.full((n,n),n*n,dtype=np.int64)
    for h in St: x1,x2=h[I],h[J]; bst=np.minimum(bst,np.minimum(x1,x2)*n+np.maximum(x1,x2))
    L2all[q]=bst
log('L2 done')
NN=n*n
def quadkey(a,b,c,dd):
    syms=[a,b,c,dd]; best=None
    for x in range(4):
        for y in range(4):
            if x==y: continue
            rest=[syms[z] for z in range(4) if z not in (x,y)]
            A,B=syms[x],syms[y]
            p=C[A,B]; gc=H[p,C[A,rest[0]]]; gd=H[p,C[A,rest[1]]]
            q=R[A,B]; key=q*NN+L2all[q,gc,gd]
            best=key if best is None else np.minimum(best,key)
    return best
# codes: 0 const, 1 s, 10+q pair, 100+Tlabel triple, BIGQ+quadkey quad
BIGT=100; BIGQ=100+T.max()+1
def setvar(elems):
    """elems: list of int arrays (same shape), -1 = absent. returns code array (-1 = zero var)"""
    E=np.stack(elems,axis=-1); E=np.sort(E,axis=-1)
    m=E.shape[-1]
    # dedupe
    for k in range(m-1,0,-1):
        dup=E[...,k]==E[...,k-1]; E[...,k]=np.where(dup,-1,E[...,k])
    E=np.sort(E,axis=-1)
    size=(E>=0).sum(-1); code=np.full(size.shape,-1,dtype=np.int64)
    bad=np.zeros(size.shape,bool)
    for x in range(m):
        for y in range(x+1,m):
            ok=(E[...,x]>=0)&(E[...,y]>=0)
            bad|=ok & (R[np.maximum(E[...,x],0),np.maximum(E[...,y],0)]==edge)
    code[size==0]=0; code[size==1]=1
    s2=(size==2); e=E[s2]; code[s2]=10+R[e[:,-2],e[:,-1]]
    if m>=3:
        s3=(size==3); e=E[s3]; a,b,c=e[:,-3],e[:,-2],e[:,-1]; code[s3]=BIGT+T[C[a,b],C[a,c]]
    if m>=4:
        s4=(size==4); e=E[s4]
        if len(e): code[s4]=BIGQ+quadkey(e[:,0],e[:,1],e[:,2],e[:,3])
    code[bad]=-1
    return code
P=np.arange(N1)-1; PP,QQ=np.meshgrid(P,P,indexing='ij')
def basemat(base):
    el=[np.full(PP.shape,b) for b in base]+[PP,QQ]
    return setvar(el)
mats={}; mats[()]=basemat(()); mats[(0,)]=basemat((0,))
for r in types:
    w=wrep[r]; mats[(w,)]=basemat((w,)); mats[(0,w)]=basemat((0,w)); log(f'type {r} w={w} built')
allc=np.unique(np.concatenate([M.ravel() for M in mats.values()]))
allc=allc[allc>=0]; assert allc[0]==0 and allc[1]==1
nv=len(allc); NONE=nv
A={k:np.where(M>=0,np.searchsorted(allc,np.maximum(M,0)),NONE) for k,M in mats.items()}
log(f'vars {nv}: pairs {((allc>=10)&(allc<BIGT)).sum()}, triples {((allc>=BIGT)&(allc<BIGQ)).sum()}, quads {(allc>=BIGQ).sum()}')
def labfull(L):
    LL=np.zeros((N1,N1),dtype=np.int64); m=L.max()+1
    LL[1:,1:]=L; LL[0,1:]=m+L[0]; LL[1:,0]=2*m+L[0]; LL[0,0]=3*m
    _,LL=np.unique(LL,return_inverse=True); return LL.reshape(N1,N1)
Lab0=labfull(lab)
specs=[(Lab0,[(A[(0,)],1)]),(Lab0,[(A[()],1),(A[(0,)],-1)]),(Lab0,[(A[()],1)])]
for r in types:
    w=wrep[r]; St=S[S[:,w]==w]; bst=I*n+J
    for h in St: bst=np.minimum(bst,h[I]*n+h[J])
    _,Lr=np.unique(bst,return_inverse=True); Lr=labfull(Lr.reshape(n,n))
    a00,a0,aw,ae=A[(0,w)],A[(0,)],A[(w,)],A[()]
    specs+=[(Lr,[(a00,1)]),(Lr,[(a0,1),(a00,-1)]),(Lr,[(aw,1),(a00,-1)]),(Lr,[(ae,1),(a0,-1),(aw,-1),(a00,1)])]
tag=f'quad{which}_t'+'_'.join(map(str,types))
pickle.dump((specs,nv,n),open(f'/tmp/j1/{tag}_specs.pkl','wb'),protocol=4)
log(f'saved {tag}')
