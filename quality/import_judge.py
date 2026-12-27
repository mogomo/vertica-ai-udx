"""import_judge.py <folder with qNN/batch_NN.csv> <folder with qNN/batch_NN.jsonl>: checks the answers and writes out/llm_main.jsonl and out/llm_negation.jsonl.
Every id must be there exactly once, in the batch it was given in, with the answer yes or no. A question with an error is left out and named."""
import sys, csv, json, glob
from common import *
A, I = sys.argv[1:3]; main, neg, bad = [], [], 0
PART = {"q09": 4, "q10": 4}; judged = {}  # only the first batches of these were judged, see PROTOCOL.md
for k in sorted(glob.glob(f"{W}/data/judge_key/q*.json")):
    n = os.path.basename(k)[:-5]; K = json.load(open(k)); err = []; got = {}
    if not os.path.isdir(f"{A}/{n}"): print(n, "no answers yet"); continue
    given = []
    for b in sorted(glob.glob(f"{I}/{n}/batch_*.jsonl"))[:PART.get(n)]:
        want = [json.loads(l)["id"] for l in open(b, encoding="utf-8")]; given += want; o = f"{A}/{n}/{os.path.basename(b)[:-6]}.csv"
        if not os.path.exists(o): err.append("missing " + os.path.basename(o)); continue
        have = []
        for r in csv.reader(open(o, encoding="utf-8-sig")):
            if not r or r[0].strip().lower() == "id": continue
            x, a = r[0].strip(), (r[1].strip().lower() if len(r) == 2 else "?"); have.append(x)
            if a not in ("yes", "no"): err.append(f"{os.path.basename(o)}: bad answer for {x}")
            got[x] = a
        if sorted(have) != sorted(want): err.append(f"{os.path.basename(o)}: {len(set(want) - set(have))} missing, {len(set(have) - set(want))} unknown, {len(have) - len(set(have))} repeated")
    if n in PART: K["key"] = {x: K["key"][x] for x in given}; judged[K["question"]] = sorted(K["key"].values())
    if err or set(got) != set(K["key"]): bad += 1; print(n, "ERROR", err[:5]); continue
    (neg if K["question"] == "N_problem" else main).extend(dict(q=K["question"], v="judge", row=i, a=got[x], p=None, ms=None) for x, i in K["key"].items()); print(n, K["question"], "ok", len(got))
for fn, R in (("llm_main", main), ("llm_negation", neg)):
    if R: open(f"{W}/out/{fn}.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in R))
json.dump(judged, open(f"{W}/data/judged_rows.json", "w"))
sys.exit(1 if bad else 0)
