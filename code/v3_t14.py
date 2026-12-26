import pickle,sys,numpy as np; sys.path.insert(0,'/tmp/j1/py'); import sdpgen
tag=sys.argv[1]
specs,nv,n=pickle.load(open(f'/tmp/j1/{tag}_specs.pkl','rb')); Zs=pickle.load(open(f'/tmp/j1/{tag}_bestZ.pkl','rb'))
c=sdpgen.coeffs(specs,Zs,nv,n)
print('v2',sdpgen.bound_from_c(c,n))
NONE=nv
# matrices: specs[0]=(Lab0,[(a0,1)]), specs[2]=(Lab0,[(ae,1)]); quad specs start at 3, each type: [(a00,1)],[(a0,1),(a00,-1)],[(aw,1),(a00,-1)],...
a0=specs[0][1][0][0]; ae=specs[2][1][0][0]
levels_q=[]; levels_t=[]; levels_p=[]
for k in range(3,len(specs),4):
    a00=specs[k][1][0][0]; aw=specs[k+2][1][0][0]
    # quad entries (i,j)-> triples {0,w,i}=a00[i,0], {0,w,j}=a00[0,j], {0,i,j}=a0[i,j], {w,i,j}=aw[i,j]
    N1=a00.shape[0]; I,J=np.meshgrid(np.arange(1,N1),np.arange(1,N1),indexing='ij')
    q=a00[1:,1:].ravel()
    levels_q.append((q,[a00[I,0].ravel(),a00[0,J].ravel(),a0[I,J].ravel(),aw[I,J].ravel()]))
    # triples {w,i,j} in aw -> pairs {w,i}=aw[i,0],{w,j}=aw[0,j],{i,j}=ae[i,j]
    levels_t.append((aw[1:,1:].ravel(),[aw[I,0].ravel(),aw[0,J].ravel(),ae[I,J].ravel()]))
N1=a0.shape[0]; I,J=np.meshgrid(np.arange(1,N1),np.arange(1,N1),indexing='ij')
levels_t.append((a0[1:,1:].ravel(),[a0[I,0].ravel(),a0[0,J].ravel(),ae[I,J].ravel()]))
levels_p.append((ae[1:,1:].ravel(),[np.ones(I.size,dtype=np.int64)]))
c2=sdpgen.pushdown(c,levels_q+levels_t+levels_p,n)
print('v3',sdpgen.bound_from_c(c2,n))
np.save(f'/tmp/j1/{tag}_c.npy',c)
