import numpy as np, sys, re
def readperms(fn):
    s=open(fn).read().replace('\\\n','')
    s=re.sub(r'\[\s*(\d+)\s*\.\.\s*(\d+)\s*\]', lambda m: '['+','.join(map(str,range(int(m.group(1)),int(m.group(2))+1)))+']', s)
    return np.array(eval(s))-1
def compute(which):
    R=np.load(f'/tmp/j1/R{which}.npy'); n=R.shape[0]
    S=readperms(f'/tmp/j1/stab{which}.txt'); C=readperms(f'/tmp/j1/cosrep{which}.txt')
    for g in list(S)+list(C[:50]):
        assert (R[np.ix_(g,g)]==R).all()
    assert all(C[i][i]==0 for i in range(n)) and all(g[0]==0 for g in S)
    I,J=np.meshgrid(np.arange(n),np.arange(n),indexing='ij')
    code=I*n+J; best=code.copy()
    for g in S: best=np.minimum(best,g[I]*n+g[J])
    _,lab=np.unique(best,return_inverse=True); lab=lab.reshape(n,n)   # Stab(0)-orbits on ordered pairs
    K=lab.max()+1; par=list(range(K))
    def f(x):
        while par[x]!=x: par[x]=par[par[x]]; x=par[x]
        return x
    def u(a,b):
        a,b=f(a),f(b)
        if a!=b: par[a]=b
    for k in range(K):
        i,j=np.argwhere(lab==k)[0]
        u(k,lab[j,i])
        c=C[i]; u(k,lab[c[0],c[j]])
        c=C[j]; u(k,lab[c[0],c[i]])
    T=np.vectorize(f)(lab)
    return R,lab,T
if __name__=='__main__':
    R,lab,T=compute(sys.argv[1]); np.save(f'/tmp/j1/lab{sys.argv[1]}.npy',lab); np.save(f'/tmp/j1/T2_{sys.argv[1]}.npy',T)
    n=R.shape[0]; mask=(np.arange(n)[:,None]!=np.arange(n)[None,:]); mask[0,:]=False; mask[:,0]=False
    print('pair orbitals',lab.max()+1,'triple vars',len(np.unique(T[mask])))
