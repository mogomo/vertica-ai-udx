"""Raw files -> data/<name>.parquet with id, text, labels (list), test (bool)."""
import csv, gzip, json, numpy as np, pandas as pd
from common import W, SEED, data, labels, Q
R = W + "/data/raw/"
def save(name, rows, test=None):
    d = pd.DataFrame(rows, columns=["id", "text", "labels"]); n0 = len(d)
    d["text"] = d.text.str.strip().str.slice(0, 4000); d = d[d.text != ""]
    if test is None:
        d = d.drop_duplicates("text").reset_index(drop=True)
        rng = np.random.default_rng(SEED); t = np.zeros(len(d), bool); t[rng.permutation(len(d))[:len(d) // 2]] = True; d["test"] = t
    else: d["test"] = d.id.isin(test); d = d.reset_index(drop=True)
    d.to_parquet(f"{W}/data/{name}.parquet")
    print(name, "raw", n0, "kept", len(d), "test", int(d.test.sum()), "median chars", int(d.text.str.len().median()))
b = [r for f in ("train", "test") for r in csv.DictReader(open(R + f"banking_{f}.csv", encoding="utf-8"))]
save("banking", [(i, r["text"], [r["category"]]) for i, r in enumerate(b)])
c = json.load(open(R + "clinc_full.json")); rows = [x for k in sorted(c) for x in c[k]]
save("clinc", [(i, t, [l]) for i, (t, l) in enumerate(rows)])
a = json.load(gzip.open(R + "abcd_v1.1.json.gz")); rows = [x for k in ("train", "dev", "test") for x in a[k]]
save("abcd", [(x["convo_id"], "\n".join(t for s, t in x["original"] if s == "customer"), [x["scenario"]["subflow"]]) for x in rows])
d = pd.read_parquet(R + "cfpb_shard0.parquet"); d["t"] = d["Consumer complaint narrative"].str.strip()
d["k"] = d.t.str.slice(0, 200); n = len(d); d = d.drop_duplicates("k"); print("cfpb after template removal", n, len(d))
d = d.sample(30000, random_state=SEED)
save("cfpb", [(int(i), t, ["P:" + str(p), "I:" + str(s), "S:" + str(u)]) for i, t, p, s, u in
              zip(d["Complaint ID"], d.t, d["Product"], d["Issue"], d["Sub-issue"])])
en = [json.loads(l) for l in open(W + "/data/massive/1.1/data/en-US.jsonl", encoding="utf-8")]
he = [json.loads(l) for l in open(W + "/data/massive/1.1/data/he-IL.jsonl", encoding="utf-8")]
ids = [x["id"] for x in en]; assert ids == [x["id"] for x in he]
rng = np.random.default_rng(SEED); t = {ids[i] for i in rng.permutation(len(ids))[:len(ids) // 2]}
for n, z in (("massive_en", en), ("massive_he", he)): save(n, [(x["id"], x["utt"], [x["intent"]]) for x in z], t)
neg = [json.loads(l) for l in open("negation.jsonl", encoding="utf-8")]
z = pd.DataFrame(neg); z["id"] = range(len(z)); z["labels"] = [["neg"]] * len(z); z["test"] = True
z.to_parquet(f"{W}/data/negation.parquet")
for q in Q:
    y = labels(q); t = data(q["ds"]).test.values
    print(f'{q["id"]:18s} {q["kind"]:9s} share {100*(y==1).sum()/(y>=0).sum():5.2f}%  test+ {((y==1)&t).sum():5d}  pool+ {((y==1)&~t).sum():5d}  ignored {(y<0).sum()}')
