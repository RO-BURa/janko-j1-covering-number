import pickle, sys, numpy as np
sys.path.insert(0,'/tmp/j1/py'); import sdpscs, sdpgen
tag=sys.argv[1]; it=int(sys.argv[2])
specs,nv,n=pickle.load(open(f'/tmp/j1/{tag}_specs.pkl','rb'))
log=lambda s: print(s,flush=True)
val,x,Zs,sol=sdpscs.solve(specs,nv,n,eps=1e-7,max_iters=it,log=log)
pickle.dump((x,Zs,sol['y'],sol['s']),open(f'/tmp/j1/{tag}_sol.pkl','wb'))
sdpgen.verify(specs,Zs,nv,n,log=log)
