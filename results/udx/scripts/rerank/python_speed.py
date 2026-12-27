# The same pairs with ONNX Runtime in Python, 1 and 9 threads. After ndcg.sh, with an exclusive CPU lock.
import json, sys, time, gzip
import numpy as np, onnxruntime as ort
from concurrent.futures import ThreadPoolExecutor
rows=[[int(a) for a in x.split("\x01")[4].split()] for x in open("big.txt",encoding="utf-8",newline="").read().split("\x02") if x]
import os; D=os.environ["REPO"]+"/third_party/"
for name,path,arena,w in (("original",D+"download/rerank.original.onnx",True,1),("split",D+"rerank/rerank.onnx",True,1),("split, no arena",D+"rerank/rerank.onnx",False,1),("original",D+"download/rerank.original.onnx",True,9),("split",D+"rerank/rerank.onnx",True,9)):
    o=ort.SessionOptions(); o.intra_op_num_threads=1; o.enable_cpu_mem_arena=arena
    S=ort.InferenceSession(path,o,providers=["CPUExecutionProvider"])
    R=rows[:60] if w==1 else rows
    f=lambda i: S.run(None,{"input_ids":np.array([i],np.int64),"attention_mask":np.ones((1,len(i)),np.int64)})
    t=time.time()
    with ThreadPoolExecutor(w) as ex: list(ex.map(f,R))
    print(ort.__version__,name,w,"threads",round(len(R)/(time.time()-t),1),"pairs/s",flush=True)
