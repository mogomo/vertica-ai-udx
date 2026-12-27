"""Same category and largest difference: the ONNX files against Python. Usage: compare.py OUT_DIR"""
import json, sys, numpy as np
d = sys.argv[1]; p = json.load(open(f"{d}/python.json")); sig = lambda x: 1 / (1 + np.exp(-np.array(x)))
rep = {}
for f in ("fp32", "int8", "int8_part"):
    r = json.load(open(f"{d}/{f}.json")); same = tot = 0; m = 0.0
    for ds in p:
        for a, b in zip(r[ds]["scores"], p[ds]["confidence"]):
            same += int(np.argmax(a)) == int(np.argmax(b)); tot += 1; m = max(m, float(np.abs(sig(a) - np.array(b)).max()))
    rep[f] = dict(accuracy={k: r[k]["accuracy"] for k in p}, average=r["average"], same_category_as_python=f"{same}/{tot}", largest_confidence_difference=m)
    print(f, rep[f])
json.dump(rep, open(f"{d}/compare.json", "w"), indent=1)
