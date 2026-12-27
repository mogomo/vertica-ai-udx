"""Reads out/*.jsonl, writes per_question.csv, verdict.json and negation.csv to the folder given as argument."""
import sys, csv, json, collections, numpy as np
from sklearn.metrics import average_precision_score
from common import *; from llmsample import sample, subsample
O = sys.argv[1]; F = json.load(open("frozen.json")); B = 2000
rd = lambda fn: [json.loads(l) for l in open(f"{W}/out/{fn}")] if os.path.exists(f"{W}/out/{fn}") else []
QQ = [q for q in Q if q["id"] in KEEP]
def boot_f1(y, w, H, C):
    """H: methods x rows (0/1). C: draws x rows (counts). returns draws x methods"""
    Hw = H * w; tp = C @ (Hw * y).T; pp = C @ Hw.T; pos = C @ (w * y); return np.where(tp > 0, 2 * tp / (pp + pos[:, None]), 0.0)
def groups(q, w, y): return [np.where(y == 1)[0]] + [np.where((y == 0) & (w == v))[0] for v in sorted(set(w[y == 0]))]
learn = {m: rd(f"learn_{m}.jsonl") + [r for r in rd(f"sizes_{m}.jsonl") if r["n"] != 200 or m not in F["models"]] + rd(f"spread_{m}.jsonl") for m in EMB}; llm = rd("llm_main.jsonl"); few = rd("llm_fewshot.jsonl")
zs = {m: rd(f"zs_main_{m}.jsonl") for m in F["zeroshot"]}
idx = collections.defaultdict(dict)
for r in llm: idx["llm", r["q"]][r["row"]] = (r["a"] == "yes", r["p"], r["ms"])
for r in few: idx["llm8", r["q"]][r["row"]] = (r["a"] == "yes", r["p"], r["ms"])
for m in zs:
    for r in zs[m]: idx[m, r["q"]][r["row"]] = (r["p"] >= .5, r["p"], r["ms"])
Lr = collections.defaultdict(list)
for m in learn:
    for r in learn[m]: Lr[r["q"], m, r["strat"], r["n"]].append(r)
rows, D = [], {}
for q, part in [(q, p) for q in QQ for p in ("all", "sub")]:
    i, w = sample(q) if part == "all" else subsample(q); y = labels(q)[i].astype(float); g = groups(q, w, y); rng = np.random.default_rng(SEED); C = np.zeros((B, len(i)))
    for a in g: C[:, a] = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), size=B)
    def add(name, hs, ap, full=None, ms=None, ex=None):
        H = np.array(hs, float); P = np.array([wprf(y, h, w) for h in H]); b = boot_f1(y, w, H, C).mean(1); lo, hi = np.percentile(b, [2.5, 97.5])
        r = dict(question=q["id"], kind=q["kind"], method=name, precision=P[:, 0].mean(), recall=P[:, 1].mean(), f1=P[:, 2].mean(), f1_low=lo, f1_high=hi, f1_seed_sd=P[:, 2].std() if len(H) > 1 else "", avg_precision=ap, f1_full_test=full if full is not None else "", ms_per_row_shared_machine=ms if ms is not None else "")
        r.update(ex or {}); rows.append(r); D[q["id"], name] = (r["f1"], b)
    for k in ["llm", "llm8"] if part == "all" else ["llm"] + list(zs):
        z = idx.get((k, q["id"]), {})
        if all(int(a) in z for a in i):
            v = [z[int(a)] for a in i]; add(k + ("" if part == "all" else "@210"), [[x[0] for x in v]], average_precision_score(y, [x[1] for x in v], sample_weight=w) if v[0][1] is not None else "", ms=float(np.median([x[2] for x in v])) if v[0][2] is not None else None)
    for (qq, m, s, n), R in sorted(Lr.items()):
        if qq == q["id"] and part == "all":
            add(f"learn/{m}/{s}/{n}", [[c == "1" for c in r["hits"]] for r in R], float(np.mean([r["full_ap"] for r in R])), float(np.mean([r["full"][2] for r in R])),
                ex=dict(one_class_seeds=sum("oneclass" in r for r in R), mean_positive_examples=float(np.mean([r["npos"] for r in R]))))
f = lambda v: round(v, 4) if isinstance(v, float) else v
K = list(dict.fromkeys(k for r in rows for k in r))
with open(f"{O}/per_question.csv", "w", newline="") as h: c = csv.DictWriter(h, K); c.writeheader(); [c.writerow({k: f(v) for k, v in r.items()}) for r in rows]
V = {}
for kind in ("ordinary", "rare", "hebrew_en", "hebrew_he"):
    ids = [q["id"] for q in QQ if (q["kind"] == kind or kind.startswith("hebrew") and q["kind"] == "hebrew" and q["id"].endswith(kind[-3:])) and (q["id"], "llm") in D]
    if not ids: continue
    for name in sorted({k[1] for k in D if k[0] in ids and not k[1].startswith("llm")}):
        if any((i, name) not in D for i in ids): continue
        ref = "llm@210" if name.endswith("@210") else "llm"
        d = {i: D[i, ref][0] - D[i, name][0] for i in ids}; b = np.mean([D[i, ref][1] - D[i, name][1] for i in ids], 0); lo, hi = np.percentile(b, [2.5, 97.5])
        V[f"{kind}|{name}"] = dict(questions=len(ids), llm_f1=round(float(np.mean([D[i, ref][0] for i in ids])), 4), f1=round(float(np.mean([D[i, name][0] for i in ids])), 4), gap_points=round(100 * float(np.mean(list(d.values()))), 2), gap_low=round(100 * float(lo), 2), gap_high=round(100 * float(hi), 2), questions_within_5=int(sum(v <= .05 for v in d.values())), per_question={k: [round(100 * float(v), 1)] + [round(100 * float(x), 1) for x in np.percentile(D[k, ref][1] - D[k, name][1], [2.5, 97.5])] for k, v in d.items()})
main = f"ordinary|learn/{F['main_model']}/active/200"
V["VERDICT"] = dict(main=main, **V.get(main, {}), result=("PASS" if V[main]["gap_points"] <= 5 else "FAIL") + (", not certain" if V[main]["gap_low"] <= 5 <= V[main]["gap_high"] else "") if main in V else "incomplete")
json.dump(V, open(f"{O}/verdict.json", "w"), indent=1); print(json.dumps(V["VERDICT"], indent=1))
for k, v in V.items():
    if k != "VERDICT": print(f'{k:42s} llm {v["llm_f1"]:.3f} f1 {v["f1"]:.3f} gap {v["gap_points"]:6.1f} [{v["gap_low"]:.1f}, {v["gap_high"]:.1f}] within5 {v["questions_within_5"]}/{v["questions"]}')
# negation
d = data("negation"); y = d.y.values; out = []
def neg(name, lang, h, s):
    a = (d.lang == lang).values; pr = d["pair"].values; po = np.mean([s[(pr == p) & (y == 1)][0] > s[(pr == p) & (y == 0)][0] for p in sorted(set(pr[a]))])
    p = wprf(y[a], h[a], np.ones(a.sum())); out.append(dict(method=name, set=lang, n=int(a.sum()), precision=f(float(p[0])), recall=f(float(p[1])), f1=f(float(p[2])), accuracy=f(float((h[a] == y[a]).mean())), pair_order=f(float(po))))
for name, R in [("llm", rd("llm_negation.jsonl"))] + [(m, rd(f"zs_negation_{m}.jsonl")) for m in F["zeroshot"]]:
    if len(R) == len(d):
        R.sort(key=lambda r: r["row"]); h = np.array([(r["a"] == "yes") if name == "llm" else (r["p"] >= .5) for r in R]); s = h.astype(float) if name == "llm" else np.array([r["p"] for r in R])
        for l in ("en", "he"): neg(name, l, h, s)
G = collections.defaultdict(list)
for r in rd("learn_negation.jsonl"): G[r["model"], r["set"]].append(r)
for (m, s), R in G.items(): p = np.mean([r["prf"] for r in R], 0); out.append(dict(method="learn/" + m, set=s, n="", precision=f(float(p[0])), recall=f(float(p[1])), f1=f(float(p[2])), accuracy=f(float(np.mean([r["acc"] for r in R]))), pair_order=f(float(np.mean([r["pair_order"] for r in R])))))
if out:
    with open(f"{O}/negation.csv", "w", newline="") as h: c = csv.DictWriter(h, list(out[0])); c.writeheader(); c.writerows(out)
    [print(r) for r in out]
