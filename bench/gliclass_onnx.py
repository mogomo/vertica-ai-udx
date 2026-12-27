"""Test A: do the ONNX files shipped with gliclass-small-v1.0 give the same logits as PyTorch? Usage: gliclass_onnx.py MODEL_DIR"""
import os,sys

import torch,numpy as np; torch.set_num_threads(1)
import onnxruntime as ort
from gliclass import GLiClassModel, ZeroShotClassificationPipeline
from transformers import AutoTokenizer
import json
M=sys.argv[1]
L=["billing","delivery","technical problem","account access","praise"]
T=json.load(open("tok/texts_short.json"))[:24]
g=GLiClassModel.from_pretrained(M); t=AutoTokenizer.from_pretrained(M,add_prefix_space=True)
p=ZeroShotClassificationPipeline(g,t,classification_type="single-label",device="cpu",progress_bar=False).pipe
i=p.prepare_inputs(T,L,same_labels=True); print({k:tuple(v.shape) for k,v in i.items()})
with torch.inference_mode(): a=g(**i).logits.numpy()
for f in ("model.onnx","model-int8-quantized.onnx"):
    o=ort.SessionOptions(); o.intra_op_num_threads=1
    s=ort.InferenceSession(f"{M}/onnx/{f}",o); print(f,os.path.getsize(f"{M}/onnx/{f}")//10**6,[x.name for x in s.get_inputs()],[x.name for x in s.get_outputs()])
    b=s.run(None,{x.name:i[x.name].numpy() for x in s.get_inputs()})[0]
    print(b.shape,a.shape,"max abs diff",np.abs(a[:, :5]-b[:, :5]).max(),"same best label",(a[:, :5].argmax(1)==b[:, :5].argmax(1)).mean())
