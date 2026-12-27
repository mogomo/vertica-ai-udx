"""Concept as the starting point of learn: base, (a) first rows chosen by the concept rule, (b) also keeps the concept examples with weight 0.1. warm.py [MODEL], default minilm."""
import json, sys, numpy as np, os
from concurrent.futures import ProcessPoolExecutor
from sklearn.linear_model import LogisticRegression
from common import *; from learn import fit
from matches_map import MAP
MODEL = (sys.argv + ["minilm"])[1]; OUT = "" if MODEL == "minilm" else "_" + MODEL
C = 10; LOW = 0.1
def bal(y): return np.where(y == 1, len(y) / (2 * max(y.sum(), 1)), len(y) / (2 * max((1 - y).sum(), 1)))
def wfit(X, y, w): return LogisticRegression(C=C if MODEL == "minilm" else 7.5 / max(float(((X - X.mean(0)) ** 2).sum(1).mean()), 0.05), max_iter=1000).fit(X, y, sample_weight=w)
def concept(c):
    L = [json.loads(l) for l in open(f"{os.environ['VAI_PACK']}/{c}.jsonl", encoding="utf-8")]; E = [x for x in L if x["type"] == "example"]
    ix = {t: i for i, t in enumerate(data("concepts").text)}; return emb("concepts", MODEL)[[ix[x["text"]] for x in E]], np.array([x["label"] == "positive" for x in E], int)
def job(a):
    e, way, seed = a; q = dict(id="m", ds=e["ds"], pos=e["pos"], ignore=e["ignore"]); X = emb(e["ds"], MODEL); y = labels(q); t = data(e["ds"]).test.values
    P = np.where(~t & (y >= 0))[0]; T = np.where(t & (y >= 0))[0]; XP, yP = X[P], y[P]; Xc, yc = concept(e["concept"]); wc = LOW * bal(yc)
    if way == "base": k = data("definitions"); order = np.argsort(-(XP @ emb("definitions", MODEL)[k.index[k.id == e["concept"]][0]]))
    else: order = np.argsort(-wfit(Xc, yc, bal(yc)).predict_proba(XP)[:, 1])
    def model(L):
        yl = yP[L]
        if way == "b": w = bal(yl) if yl.min() != yl.max() else np.ones(len(yl)); return wfit(np.r_[XP[L], Xc], np.r_[yl, yc], np.r_[w, wc])
        return None if yl.min() == yl.max() else wfit(XP[L], yl, bal(yl))
    rnd = np.random.default_rng([seed, 7]).permutation(len(P)); L = list(order[:10]); s = set(L); L += [i for i in rnd if i not in s][:10]; free = np.ones(len(P), bool); free[L] = False; R = []
    while True:
        m = model(np.array(L))
        if len(L) in (50, 200):
            h = m.predict_proba(X[T])[:, 1] >= .5 if m is not None else np.zeros(len(T), bool)
            R.append(dict(concept=e["concept"], ds=e["ds"], border=e["border"], way=way, seed=seed, n=len(L), npos=int(yP[L].sum()), prf=[round(float(v), 4) for v in wprf(y[T], h, np.ones(len(T)))]))
        if len(L) == 200: return R
        if m is None: new = [i for i in order if free[i]][:5]
        else:
            p = m.predict_proba(XP)[:, 1]; new = [i for i in np.argsort(np.abs(p - .5)) if free[i]][:5]; s = set(new); new += [i for i in np.argsort(-p) if free[i] and i not in s][:2]
        s = set(new); new += [i for i in rnd if free[i] and i not in s][:10 - len(new)]; L += new; free[new] = False
if __name__ == "__main__":
    J = [(e, w, s) for e in MAP if e["ds"] in ("abcd", "banking") for w in ("base", "a", "b") for s in range(5)]
    with ProcessPoolExecutor(int(os.environ.get("PROCS", "12"))) as ex: R = [x for r in ex.map(job, J) for x in r]
    open(f"{W}/out/warm{OUT}.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in R))
    f = lambda c, d, w, n: 100 * np.mean([r["prf"][2] for r in R if (r["concept"], r["ds"], r["way"], r["n"]) == (c, d, w, n)]); K = [(e["concept"], e["ds"], e["border"]) for e in MAP if e["ds"] in ("abcd", "banking")]; S = {}
    for n in (50, 200):
        A = np.array([[f(c, d, w, n) for w in ("base", "a", "b")] for c, d, b in K if not b])
        for (c, d, b) in K: print(n, c, d, "border" if b else "", [round(f(c, d, w, n), 1) for w in ("base", "a", "b")])
        for j, w in ((1, "a"), (2, "b")):
            z = A[:, j] - A[:, 0]; rng = np.random.default_rng(0); bs = [rng.choice(z, len(z)).mean() for _ in range(5000)]; S[f"{w}_{n}"] = dict(base=round(A[:, 0].mean(), 1), f1=round(A[:, j].mean(), 1), diff=round(z.mean(), 1), low=round(float(np.percentile(bs, 2.5)), 1), high=round(float(np.percentile(bs, 97.5)), 1), better_pairs=int((z > 0).sum()))
    S["pack_stays"] = any(S[f"{w}_50"]["diff"] >= 5 and S[f"{w}_200"]["diff"] >= 0 for w in "ab"); json.dump(S, open(f"{W}/out/warm_summary{OUT}.json", "w"), indent=1); print(json.dumps(S, indent=1)); print("DONE warm")
