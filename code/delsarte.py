import numpy as np, sys
from scipy.optimize import linprog
sys.path.insert(0,'/tmp/j1/py'); from salp import eigmatrix
R=np.load('/tmp/j1/R11.npy'); P,mult=eigmatrix(R); k=np.bincount(R[0]); n=266; d=5
# Q = n * P^{-1}: Q[i,j]; Delsarte: a Q >= 0 where a inner distribution
Q=n*np.linalg.inv(P)  # rows relations i, cols eigenspaces j ; Q[0,j]=mult_j
print(np.round(Q[0],3), mult)
def lp(fix={}):
    # vars a1..a4 ; a0=1 ; a4(edge)=0 ; maximize sum a
    A=[];b=[]
    for j in range(len(mult)):
        A.append(-Q[1:,j]); b.append(Q[0,j])
    bounds=[(0,None)]*4; bounds[3]=(0,0)
    for i,v in fix.items(): bounds[i-1]=v
    r=linprog(-np.ones(4),A_ub=A,b_ub=b,bounds=bounds,method='highs')
    return 1-r.fun if r.status==0 else None, r.x
print('plain',lp())
print('a3=0',lp({3:(0,0)}))
print('a3=0,a2=0',lp({3:(0,0),2:(0,0)}))
print('a1=0',lp({1:(0,0)}))
# given size 71, range of a3, a2, a1
for i in [1,2,3]:
    for sgn in [1,-1]:
        c=np.zeros(4); c[i-1]=sgn
        A=[];b=[]
        for j in range(len(mult)): A.append(-Q[1:,j]); b.append(Q[0,j])
        r=linprog(c,A_ub=A,b_ub=b,A_eq=[np.ones(4)],b_eq=[70],bounds=[(0,None)]*3+[(0,0)],method='highs')
        print('size71 a%d %s'%(i,'min' if sgn==1 else 'max'), r.fun*sgn if r.status==0 else r.status)
