import re, numpy as np, sys
sys.path.insert(0,'/tmp/j1/py'); from load import load
def gens(fn):
    s=open(fn).read().replace('\\\n','')
    return [np.array(g)-1 for g in eval(s)]
def orbitals(gs, n):
    # union-find on pairs
    parent=np.arange(n*n)
    def find(x):
        r=x
        while parent[r]!=r: r=parent[r]
        while parent[x]!=r: parent[x],x=r,parent[x]
        return r
    I,J=np.meshgrid(np.arange(n),np.arange(n),indexing='ij'); P=(I*n+J).ravel()
    for g in gs:
        Q=(g[I]*n+g[J]).ravel()
        for a,b in zip(P,Q):
            ra,rb=find(a),find(b)
            if ra!=rb: parent[ra]=rb
    roots=np.array([find(x) for x in range(n*n)])
    _,lab=np.unique(roots,return_inverse=True)
    R=lab.reshape(n,n)
    # renumber: relation of diagonal = 0, sorted by first row
    order=[]; 
    for j in range(n):
        if R[0,j] not in order: order.append(R[0,j])
    mp={r:i for i,r in enumerate(order)}
    return np.vectorize(mp.get)(R)
if __name__=='__main__':
    for name,gf,ef,n in [('11','/tmp/j1/gensL.txt','/tmp/j1/g11.txt',266),('7','/tmp/j1/gensH.txt','/tmp/j1/g7.txt',1045)]:
        R=orbitals(gens(gf),n); np.save(f'/tmp/j1/R{name}.npy',R)
        k=np.bincount(R[0]); print(name,'rank',len(k),'valencies',k.tolist())
        E=load(ef); print(' edge relations',sorted(set(R[a,b] for a,b in E)),' symmetric?', all((R==r).sum()==((R==r)&(R.T==r)).sum() for r in range(len(k))))
