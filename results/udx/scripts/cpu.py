# the same texts embedded on two processors, one text per batch
import numpy as np,json
def rd(f):
    a={int(l.split('|',1)[0]):json.loads(l.split('|',1)[1]) for l in open(f)}; return np.array([a[i] for i in range(len(a))])
n=lambda a:a/np.linalg.norm(a,axis=1,keepdims=True)
D='./'; R={'int8':'reft_model_qint8_avx512_vnni_onnx.npy','fp32':'reft_model_onnx.npy'}; E={'int8':'eon_q8.txt','fp32':'eon_fp.txt'}
fp=np.load(D+R['fp32'])
for k in R:
    a=np.load(D+R[k]); b=rd(D+'tmp/'+E[k]); c=(n(a)*n(b)).sum(1); d=np.abs(a-b)
    print(k,'texts',len(a),'max abs diff %.2e'%d.max(),'mean abs diff %.2e'%d.mean(),'cosine min %.7f p1 %.7f median %.7f'%(c.min(),np.percentile(c,1),np.median(c)),'texts with max diff > 1e-5:',int((d.max(1)>1e-5).sum()),'> 1e-3:',int((d.max(1)>1e-3).sum()))
    S=n(a)@n(a).T; T=n(b)@n(a).T; np.fill_diagonal(S,-9); np.fill_diagonal(T,-9)
    t=lambda M:np.argsort(-M,1)[:,:10]
    s,u=t(S),t(T); print('  search with the cluster vector in the vectors of the first machine: same best hit %.4f, common in top 10 %.4f, largest change of a cosine %.2e'%((s[:,0]==u[:,0]).mean(),np.mean([len(set(x)&set(y))/10 for x,y in zip(s,u)]),np.abs(S-T).max()))
a=np.load(D+R['int8']); c=(n(a)*n(fp)).sum(1); print('for comparison int8 against fp32 on one machine: cosine min %.4f median %.4f'%(c.min(),np.median(c)))
T=[x for x in open(D+'tmp/reft.txt',encoding='utf-8',newline='').read().split('\x02') if x]; T=[x.split('\x01',1)[1] for x in T]
u=[i for i,x in enumerate(T) if T.index(x)==i]; print('different texts:',len(u))
for k in R:
    a=n(np.load(D+R[k]))[u]; b=n(rd(D+'tmp/'+E[k]))[u]; S=a@a.T; Q=b@a.T; np.fill_diagonal(S,-9); np.fill_diagonal(Q,-9)
    s,t=np.argsort(-S,1)[:,:10],np.argsort(-Q,1)[:,:10]
    print(k,'without duplicates: same best hit %.4f, common in top 10 %.4f'%((s[:,0]==t[:,0]).mean(),np.mean([len(set(x)&set(y))/10 for x,y in zip(s,t)])))
