import numpy as np,json,sys
r=np.load(sys.argv[1]); a={}
for l in open(sys.argv[2]):
    i,v=l.split('|',1); a[int(i)]=json.loads(v)
a=np.array([a[i] for i in range(len(r))]); c=(a*r).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(r,axis=1)
print(sys.argv[3],a.shape,'max abs diff %.2e'%np.abs(a-r).max(),'min cosine %.7f'%c.min(),'rows with cosine < 0.99999:',int((c<0.99999).sum()))
