"""The reference: the gliner2 package on the 800 rows, one text per call. Usage: eval_python.py MODEL_DIR ROWS.json OUT.json"""
import json, sys
import numpy as np, torch
from gliner2 import AutoExtractor
torch.set_num_threads(12)
m = AutoExtractor.from_pretrained(sys.argv[1], map_location="cpu").eval()
R = json.load(open(sys.argv[2])); res = {}
for ds, v in R.items():
    with torch.inference_mode():
        r = m.batch_classify_text(v["texts"], {"answer": {"labels": v["labels"], "multi_label": True, "cls_threshold": 0.0}}, batch_size=1, include_confidence=True)
    P = []
    for z in r:
        c = {x["label"]: x["confidence"] for x in z["answer"]}
        P.append([c[l] for l in v["labels"]])
    res[ds] = {"accuracy": 100 * float(np.mean([int(np.argmax(p)) == g for p, g in zip(P, v["gold"])])), "confidence": P}
    print(ds, res[ds]["accuracy"], flush=True)
json.dump(res, open(sys.argv[3], "w")); print("DONE")
