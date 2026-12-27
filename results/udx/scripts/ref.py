import numpy as np, onnxruntime as ort, json, random
from tokenizers import Tokenizer
M='paraphrase-multilingual-MiniLM-L12-v2'
tk=Tokenizer.from_file(M+"/tokenizer.json"); tk.padding=None; tk.truncation=None; tk=tk.compile()
print('ort',ort.__version__)
base=["The printer does not work after the update.","I want to cancel my contract, this is the third time I call.",
"Ich habe meine Rechnung zweimal bezahlt.","אני רוצה לבטל את המנוי שלי","Thank you, the problem is solved!",
"注文した商品がまだ届いていません。","Le colis est arrivé cassé et personne ne répond.","ok","",
"The delivery was fast and the driver was friendly, but the box was open and one of the two cables was missing, so I cannot use the device until you send me the right one."]
o=ort.SessionOptions(); o.intra_op_num_threads=4
def emb(sess,ids):
    w=max(map(len,ids)); a=np.ones((len(ids),w),np.int64); m=np.zeros((len(ids),w),np.int64)
    for i,x in enumerate(ids): a[i,:len(x)]=x; m[i,:len(x)]=1
    names=[i.name for i in sess.get_inputs()]
    f={'input_ids':a,'attention_mask':m,'token_type_ids':np.zeros_like(a)}
    h=sess.run(None,{k:f[k] for k in names})[0]
    return (h*m[...,None]).sum(1)/m.sum(1)[:,None]
ids=[tk.encode(t).ids for t in base]
out={}
for f in ('model.onnx','model_qint8_avx512_vnni.onnx','model_quint8_avx2.onnx'):
    s=ort.InferenceSession(M+'/onnx/'+f,o,providers=['CPUExecutionProvider'])
    print(f,[i.name for i in s.get_inputs()],[(x.name,x.shape) for x in s.get_outputs()])
    out[f]=np.stack([emb(s,[i])[0] for i in ids])
r=out['model.onnx']
for f in out: print(f,'cos to fp32',np.round((out[f]*r).sum(1)/np.linalg.norm(out[f],axis=1)/np.linalg.norm(r,axis=1),4))
np.savez('ref.npz',**{k.replace('.','_'):v for k,v in out.items()})
with open('base.txt','w') as fo:
    for i,x in enumerate(ids): fo.write(f"{i}|[{','.join(map(str,x))}]\n")
# 100,000 short texts: customer-support like sentences from word lists, 3 languages mixed
random.seed(1)
S=["the printer","my order","the invoice","your app","the driver","my account","the new router","the refund","this subscription","the support team",
"meine Rechnung","das Paket","החשבונית","ההזמנה שלי","הטכנאי","ma commande","le livreur"]
V=["does not work","arrived late","is still missing","was charged twice","never answered","stopped after the update","is much better now","keeps losing the connection",
"funktioniert nicht","ist zu spät","לא הגיעה","עדיין לא עובד","n'est pas arrivée","ne répond pas","was easy to install","needs a new password"]
T=["please help","I am going to cancel","thank you","this is the third time","and nobody calls back","since last Monday","I want my money back","can you check it",
"seit gestern","אני רוצה לבטל","depuis une semaine","what should I do now","before Friday if possible","it was fine last year","number %d"]
n=100000; lens=[]
with open('texts100k.txt','w') as f, open('ids100k.txt','w') as g:
    txt=[]
    for i in range(n):
        t=f"{random.choice(S)} {random.choice(V)}"
        for k in range(random.randint(0,3)): t+=", "+random.choice(T).replace('%d',str(random.randint(1000,99999)))
        txt.append(t)
    for i,e in enumerate(tk.encode_batch(txt)):
        lens.append(len(e.ids)); g.write(f"{i}|[{','.join(map(str,e.ids))}]\n"); f.write(txt[i]+'\n')
print('tokens mean',np.mean(lens),'p50',np.median(lens),'p95',np.percentile(lens,95),'max',max(lens))
