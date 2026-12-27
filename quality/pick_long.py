"""Freezes the way to treat long texts, by the rule in PROTOCOL.md: best mean F1 on the 6 development questions, but a way with MiniLM
is taken if it is within 2 points of granite."""
import json, collections, numpy as np
from common import *
d = collections.defaultdict(lambda: collections.defaultdict(list))
for r in map(json.loads, open(f"{W}/out/longdev.jsonl")): d[r["model"]][r["q"]].append(r["full"][2])
T = {m: {q: round(100 * float(np.mean(v)), 1) for q, v in z.items()} for m, z in d.items()}; S = {m: round(float(np.mean(list(z.values()))), 2) for m, z in T.items()}
for m in T: print(m, S[m], T[m])
b = max((m for m in S if m != "granite"), key=S.get); m = "granite" if S["granite"] - S[b] > 2 else b
json.dump(dict(model=m, mean=S, per_question=T), open("frozen_long.json", "w"), indent=1); json.dump(dict(model=m, mean=S, per_question=T), open(f"{W}/out/frozen_long.json", "w"), indent=1); print("FROZEN", m)
