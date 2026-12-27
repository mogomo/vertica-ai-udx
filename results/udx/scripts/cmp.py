import numpy as np, json, sys
ref=np.load('ref.npz')[sys.argv[1]]
a={}
for l in open(sys.argv[2]):
    i,v=l.split('|',1); a[int(i)]=json.loads(v)
a=np.array([a[i] for i in range(len(ref))])
c=(a*ref).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(ref,axis=1)
print(sys.argv[1],a.shape,'max abs diff %.2e'%np.abs(a-ref).max(),'min cosine %.7f'%c.min())
