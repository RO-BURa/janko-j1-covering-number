# Bose-Mesner LP/SDP with local alpha cuts (Sherali-Adams style) for vertex-transitive graph from scheme R
import numpy as np, sys
from scipy.optimize import linprog
def eigmatrix(R):
    n=R.shape[0]; d=R.max()+1
    A=[(R==i).astype(float) for i in range(d)]
    rng=np.random.default_rng(1); M=sum(rng.standard_normal()*A[i] for i in range(1,d))
    w,V=np.linalg.eigh(M)
    groups=[]; i=0
    while i<n:
        j=i
        while j+1<n and abs(w[j+1]-w[i])<1e-6: j+=1
        groups.append(V[:,i:j+1]); i=j+1
    P=np.zeros((len(groups),d)); mult=[]
    for gi,U in enumerate(groups):
        u=U[:,0]
        for k in range(d): P[gi,k]=u@A[k]@u
        mult.append(U.shape[1])
    return P,mult
def cut_vectors(R,T):
    # for each vertex v, m_i(v)=|T cap R_i(v)|
    d=R.max()+1; T=np.array(sorted(T))
    M=np.stack([np.bincount(R[v,T],minlength=d) for v in range(R.shape[0])])
    return np.unique(M,axis=0)
def solve(R, edge_rels, cuts, verbose=False):
    # cuts: list of (T, a) ; variables c_0..c_{d-1}; c_0 = s
    n=R.shape[0]; d=R.max()+1; k=np.bincount(R[0]); P,mult=eigmatrix(R)
    triv=[i for i in range(len(mult)) if mult[i]==1 and abs(P[i,1:]-k[1:]).max()<1e-6][0]
    rows=[];rhs=[]
    def le(vec,b): rows.append(vec); rhs.append(b)
    def feasible(s):
        A=[];b=[]
        # variables c_1..c_{d-1}; c0=s
        for j in range(len(mult)):
            if j==triv: continue
            # -(s*P[j,0] + sum c_i P[j,i]) <= 0
            A.append(-P[j,1:]); b.append(s*P[j,0])
        # trivial: sum c_i k_i + s >= n s^2
        A.append(-k[1:].astype(float)); b.append(s-n*s*s)
        for T,a in cuts:
            for m in cut_vectors(R,T):
                # sum_i c_i m_i <= a s  (c0 = s)
                A.append(m[1:].astype(float)); b.append(a*s-m[0]*s)
                # |T| s - sum c_i m_i <= a(1-s)
                A.append(-m[1:].astype(float)); b.append(a*(1-s)-len(T)*s+m[0]*s)
        bounds=[]
        for i in range(1,d):
            if i in edge_rels: bounds.append((0,0))
            else: bounds.append((max(0,2*s-1),s))
        r=linprog(np.zeros(d-1),A_ub=np.array(A),b_ub=np.array(b),bounds=bounds,method='highs')
        return r.status==0, r
    lo,hi=0.0,0.5
    for _ in range(40):
        mid=(lo+hi)/2
        if feasible(mid)[0]: lo=mid
        else: hi=mid
    return n*lo, n*hi
if __name__=='__main__':
    R=np.load('/tmp/j1/R11.npy'); print('G11 theta-like', solve(R,{4},[]))
    R=np.load('/tmp/j1/R7.npy'); print('G7 theta-like', solve(R,{10},[]))
