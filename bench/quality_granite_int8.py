"""Test A: can another int8 setting keep the quality of the Granite model? Run in the work folder; writes out/quality_granite_int8.json"""
import json,os,subprocess,sys
sys.path.insert(0,"bench"); import numpy as np
from scipy.stats import spearmanr
from cpulock import hold
from onnxruntime.quantization import quantize_dynamic, QuantType
G="granite-embedding-97m-multilingual-r2"; src=f"../models/{G}/onnx/model.onnx"
pc=f"variants/{G}.int8pc.onnx"; mm=f"variants/{G}.int8matmul.onnx"
gold=json.load(open("tok/gold.json")); res={}
def q(f):
    v={}
    for s in ("stsb_a","stsb_b","bele_heb_q","bele_heb_d"):
        subprocess.run(["build/ort_bench","--model",f,"--tokens",f"tok/{G}.{s}.bin","--batch","16","--pool","cls","--pad","179935","--intra","6","--cpus","0,1,3,6,8,10","--dump","work/g.bin"],check=True)
        h=np.fromfile("work/g.bin","<i4",2); v[s]=np.fromfile("work/g.bin","<f4",offset=8).reshape(h[0],h[1])
    t=np.argsort(-(v["bele_heb_q"]@v["bele_heb_d"].T),axis=1,kind="stable")[:,:10]
    n=np.mean([sum(1/np.log2(i+2) for i,x in enumerate(a) if x==g[0]) for a,g in zip(t,gold["bele_heb"])])
    return {"stsb_en_spearman":float(spearmanr((v["stsb_a"]*v["stsb_b"]).sum(1),gold["stsb"]).statistic),"belebele_he_ndcg10":float(n)}
with hold("../cpu.lock",False):
    quantize_dynamic(src,pc,weight_type=QuantType.QInt8,per_channel=True,op_types_to_quantize=["MatMul","Gemm","Gather"])
    quantize_dynamic(src,mm,weight_type=QuantType.QInt8,per_channel=True,op_types_to_quantize=["MatMul"])
    for t,f in (("int8 per channel",pc),("int8 per channel, MatMul only",mm),("shipped quint8_avx2",f"../models/{G}/onnx/model_quint8_avx2.onnx")):
        res[t]={**q(f),"file_mb":os.path.getsize(f)//10**6}; print(t,res[t],flush=True)
json.dump({G:res},open("out/quality_granite_int8.json","w"),indent=1); os.remove("work/g.bin"); os.remove(pc); os.remove(mm); print("DONE")
