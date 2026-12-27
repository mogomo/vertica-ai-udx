"""e5-small with 8-bit weights: the two questions on long complaints with 512 (e58) and 128 word pieces (e58s), and the calendar question in Arabic.
Before: INT8=e5 TOKENS=128 embed_int8.py questions cfpb. Settings of learn.py spread."""
import json, numpy as np, common, embed_int8, learn, os
from concurrent.futures import ProcessPoolExecutor
from common import *
def show(m, q, ns=(50, 200, 1000), F=("spread", "balanced", "half")):
    with ProcessPoolExecutor(5) as ex: R = [r for x in ex.map(learn.job, [(q, m, "active", s, [tuple(F)], ns) for s in range(5)]) for r in x]
    print(m, q["id"], {n: round(100 * float(np.mean([r["sample"][2] for r in R if r["n"] == n])), 1) for n in ns}, flush=True)
if __name__ == "__main__":
    for q in Q:
        if q["id"] in ("F1_debt", "F2_mortgage"): show("e58", q); show("e58s", q)
    he = data("massive_he"); R = {json.loads(l)["id"]: json.loads(l)["utt"].strip() for l in open(f"{W}/data/massive/1.1/data/ar-SA.jsonl", encoding="utf-8")}
    f = f"{W}/data/massive_ar.parquet"; he.assign(text=[R[i] for i in he.id]).to_parquet(f)
    with ProcessPoolExecutor(int(os.environ.get("THREADS", "8")), initializer=embed_int8.init) as ex: np.save(f"{W}/data/emb_massive_ar_e58.npy", np.array(list(ex.map(embed_int8.one, data("massive_ar").text.tolist(), chunksize=50))))
    base = [q for q in Q if q["id"] == "H1_calendar_he"][0]; show("e58", dict(base, ds="massive_ar"))  # the name of the question stays H1_calendar_he, the texts are Arabic
