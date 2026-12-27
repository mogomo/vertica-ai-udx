# reference for text in, embedding out: tokenizers 0.23.3 + ONNX Runtime in Python, one text at a time
import numpy as np, onnxruntime as ort, tokenizers, json
M='paraphrase-multilingual-MiniLM-L12-v2'
tk=tokenizers.Tokenizer.from_file(M+'/tokenizer.json'); tk.no_padding(); tk.enable_truncation(128)
print('tokenizers',tokenizers.__version__,'onnxruntime',ort.__version__)
exec(open('ref.py').read().split("base=[")[0].split("tk=")[0])
src=open('ref.py').read(); base=eval('['+src.split('base=[')[1].split(']\n')[0]+']')
extra=["   leading and   many spaces  ","Tab\tand line","😀 emoji 👩‍👩‍👧 family","ＦＵＬＬ ｗｉｄｔｈ","e\u0301 combining","شكرا جزيلا على المساعدة","ขอบคุณมาก","Спасибо, всё работает","a"*3000,
"The customer wrote a very long complaint. "*200,"הלקוח כתב תלונה ארוכה מאוד. "*200,"注文した商品がまだ届いていません。"*100,"x","1234567890"*20,"C:\\temp\\file.txt, 50% off; see http://example.com/a?b=c&d=e"]
t=base+extra+open('texts100k.txt',encoding='utf-8').read().split('\n')[:2000-len(base)-len(extra)]
o=ort.SessionOptions(); o.intra_op_num_threads=2
for f in('model.onnx','model_qint8_avx512_vnni.onnx'):
    s=ort.InferenceSession(M+'/onnx/'+f,o); v=[]
    for x in t:
        i=np.array([tk.encode(x).ids],np.int64); h=s.run(None,{'input_ids':i,'attention_mask':np.ones_like(i),'token_type_ids':np.zeros_like(i)})[0]
        v.append(h[0].mean(0))
    np.save('reft_'+f.replace('.','_')+'.npy',np.array(v))
with open('tmp/reft.txt','w',encoding='utf-8',newline='') as g:
    for i,x in enumerate(t): g.write(f'{i}\x01{x}\x02')
print(len(t),'texts, longest',max(len(x.encode()) for x in t),'bytes; cut at 128 tokens:',sum(len(tk.encode(x).ids)==128 for x in t))
