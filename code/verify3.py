# Verify a triple-SDP dual certificate: alpha <= c0 + sum_{v>=1} max(c_v,0), using 0<=y<=1
import numpy as np, sys
which=sys.argv[1]; C=np.load(f'/tmp/j1/cert3_{which}.npz')
Zlab,Lab,y0,yy,nv,n=C['Zlab'],C['Lab'],C['y0'],C['yy'],int(C['nv']),int(C['n'])
TER=[[(y0,1)],[(yy,1),(y0,-1)],[(yy,1)]]
c=np.zeros(nv+1); c[1]+=n
for m,terms in enumerate(TER):
    Z=Zlab[m][Lab]; Z=(Z+Z.T)/2
    lam=np.linalg.eigvalsh(Z); lmin=lam.min(); N=Z.shape[0]
    eps=max(0.0,-lmin)+1e-9*max(1,np.abs(lam).max())   # shift to make PSD with margin
    Zs=Z+eps*np.eye(N)
    for Mv,sg in terms:
        c+=sg*np.bincount(Mv.ravel(),weights=Zs.ravel(),minlength=nv+1)
    print('matrix',m,'lambda_min',lmin,'shift',eps)
c=c[:nv]
# Lagrangian: n*x1 <= sum_v c_v x_v  for all feasible x (x0=1, 0<=x_v<=1)
bound=c[0]+np.clip(c[1:],0,None).sum()
print('c0',c[0],'positive slack sum',np.clip(c[1:],0,None).sum(),'=> alpha <=',bound)
