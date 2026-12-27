"""export_judge.py <folder> <group...>: writes the test rows without labels, for a judge. The key goes to data/judge_key/ and stays there."""
import sys, csv, json, zlib, numpy as np
from common import *; from llmsample import sample
O = sys.argv[1]; HINT = " Answer yes only if this is the main reason for the message."
SYS = "You read customer messages and answer one question about each message. Answer only yes or no."
NEG = dict(id="N_problem", ds="negation", kind="negation", text="Does the customer say that there is a problem now?")
G = {"ordinary": "ordinary", "rare": "rare", "hebrew": "pairs", "negation": "negation"}; LIST = [q for k in ("ordinary", "rare", "hebrew") for q in Q if q["kind"] == k] + [NEG]
os.makedirs(f"{W}/data/judge_key", exist_ok=True); used = set()
for n, q in enumerate(LIST, 1):
    if G[q["kind"]] not in sys.argv[2:]: continue
    if q["kind"] != "negation" and not os.path.exists(f"{W}/data/emb_{q['ds']}_minilm.npy"): print(name, "waits for embeddings"); continue
    name = f"q{n:02d}"; rng = np.random.default_rng([SEED, 99, n]); T = data(q["ds"]).text
    if q["kind"] == "negation": # the two sentences of a pair go to different batches
        d = data("negation"); parts = [[], []]
        for j, p in enumerate(rng.permutation(sorted(set(d["pair"])))):
            a = [int(i) for i in np.where((d["pair"] == p).values)[0]]; k = int(rng.integers(2)); parts[0].append(a[k]); parts[1].append(a[1 - k])
        B = [[p[i] for i in rng.permutation(len(p))] for p in parts]
    else:
        idx = [int(i) for i in rng.permutation(sample(q)[0])]; B, cur, size = [], [], 0
        for i in idx:
            s = len(json.dumps(dict(id="xxxxxxxx", text=T[i]), ensure_ascii=False).encode()) + 1
            if cur and (len(cur) == 150 or size + s > 60000): B.append(cur); cur, size = [], 0
            cur.append(i); size += s
        B.append(cur)
    os.makedirs(f"{O}/{name}", exist_ok=True); h = "" if q["kind"] == "negation" else HINT
    open(f"{O}/{name}/question.txt", "w").write(f"{SYS}\n\nQuestion: {q['text']}{h}\n")
    key = {}
    for b, rows in enumerate(B, 1):
        with open(f"{O}/{name}/batch_{b:02d}.jsonl", "w", encoding="utf-8") as f:
            for i in rows:
                while (x := "".join(rng.choice(list("abcdefghjkmnpqrstuvwxyz23456789"), 8))) in used: pass
                used.add(x); key[x] = i; f.write(json.dumps(dict(id=x, text=T[i]), ensure_ascii=False) + "\n")
    json.dump(dict(question=q["id"], key=key), open(f"{W}/data/judge_key/{name}.json", "w"))
I = []
for n, q in enumerate(LIST, 1):
    k = f"{W}/data/judge_key/q{n:02d}.json"
    if os.path.exists(k) and os.path.isdir(f"{O}/q{n:02d}"): I.append((f"q{n:02d}", G[q["kind"]], len(json.load(open(k))["key"]), len([f for f in os.listdir(f"{O}/q{n:02d}") if f.startswith("batch")])))
with open(f"{O}/INDEX.csv", "w", newline="") as f: c = csv.writer(f); c.writerow(["question_id", "group", "rows", "files"]); c.writerows(I)
print(I)
