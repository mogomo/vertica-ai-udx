"""Reads the development results and writes frozen.json. Rule: best mean F1 over the development questions, at 200 examples.
Classifier settings are chosen per strategy, over both embedding models. Then the main model."""
import json, collections, numpy as np
from common import *; from llmsample import sample
R = [json.loads(l) for l in open(f"{W}/out/learn_dev.jsonl")]; g = lambda key, f=lambda r: True: {k: float(np.mean(v)) for k, v in _g(key, f).items()}
def _g(key, f):
    d = collections.defaultdict(list)
    for r in R:
        if r["n"] == 200 and f(r): d[key(r)].append(r["full"][2])
    return d
F = {"learn": {}}
for s in ("random", "search", "active"):
    t = sorted(g(lambda r: (r["C"], r["cw"], r["th"]), lambda r: r["strat"] == s).items(), key=lambda x: -x[1]); print(s, [(k, round(v, 3)) for k, v in t]); F["learn"][s] = list(t[0][0])
ok = lambda r: r["strat"] == "active" and [r["C"], r["cw"], r["th"]] == F["learn"]["active"]
mm = g(lambda r: r["model"], ok); print("active, 200, per model", mm)
F["models"] = ["potion", "minilm"]; F["main_model"] = max(F["models"], key=lambda m: mm[m])
for m in F["models"]: print(m, {k: round(v, 3) for k, v in g(lambda r: r["q"], lambda r: ok(r) and r["model"] == m).items()})
L = [json.loads(l) for l in open(f"{W}/out/llm_dev.jsonl")] if os.path.exists(f"{W}/out/llm_dev.jsonl") else []
def score(rows, hit, small=False):
    r = {}
    for q in Q:
        if q["kind"] != "dev": continue
        i, w = sample(q, small); y = labels(q)[i]; h = {x["row"]: hit(x) for x in rows if x["q"] == q["id"]}
        if len(h) == len(i): r[q["id"]] = [round(v, 3) for v in wprf(y, [h[int(k)] for k in i], w)]
    return r
if L:
    sc = {v: score([x for x in L if x["v"] == v], lambda x: x["a"] == "yes", True) for v in ("plain", "main")}; print(json.dumps(sc, indent=1))
    F["llm_prompt"] = max(sc, key=lambda v: np.mean([z[2] for z in sc[v].values()]))
F["llm_prompt"] = F.get("llm_prompt", "main")
F["zeroshot"] = {}
for m in ("gliner2", "gliner25", "gliclass"):
    fn = f"{W}/out/zs_dev_{m}.jsonl"
    if os.path.exists(fn):
        Z = [json.loads(l) for l in open(fn)]; sc = {v: score([x for x in Z if x["v"] == v], lambda x: x["p"] >= .5, True) for v in ("alone", "other")}; print(m, json.dumps(sc)); F["zeroshot"][m] = max(sc, key=lambda v: np.mean([z[2] for z in sc[v].values()]))
json.dump(F, open("frozen.json", "w"), indent=1); print(json.dumps(F))
