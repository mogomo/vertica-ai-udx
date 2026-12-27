"""Runs an ONNX file on the 800 rows, one text per call, one thread per call, several calls side by side.
Usage: eval_onnx.py MODEL.onnx INPUTS.json OUT.json [parallel calls]"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, onnxruntime as ort
f, inp, out = sys.argv[1:4]; par = int(sys.argv[4]) if len(sys.argv) > 4 else 12
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
s = ort.InferenceSession(f, so, providers=["CPUExecutionProvider"])
R = json.load(open(inp)); res = {}
run = lambda x: s.run(None, {"input_ids": np.array([x[0]], np.int64), "label_positions": np.array(x[1], np.int64)})[0].tolist()
for ds, v in R.items():
    with ThreadPoolExecutor(par) as ex: L = list(ex.map(run, v["inputs"]))
    res[ds] = {"accuracy": 100 * float(np.mean([int(np.argmax(l)) == g for l, g in zip(L, v["gold"])])), "scores": L}
    print(ds, res[ds]["accuracy"], flush=True)
res["average"] = float(np.mean([res[d]["accuracy"] for d in R])); print("average", res["average"])
json.dump(res, open(out, "w")); print("DONE")
