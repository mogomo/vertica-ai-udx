"""learn: embeddings + logistic regression. Usage: learn.py dev | main | negation | matches. Writes JSON lines to out/."""
import sys, json, time, warnings, os, zlib, numpy as np
from concurrent.futures import ProcessPoolExecutor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from common import *
warnings.filterwarnings("ignore")
NS = (50, 200, 1000)

def fit(X, y, C, cw):
    if C == "spread": C = 7.5 / max(float(((X - X.mean(0)) ** 2).sum(1).mean()), 0.05)  # as src/engine/learner.h since the change of the default model
    return LogisticRegression(C=C, class_weight=cw, max_iter=1000).fit(X, y)

def cv_threshold(X, y, C, cw, seed=0, k=5):
    """best F1 on out-of-fold scores of the labelled examples; 0.5 if there are too few of a class"""
    k = min(k, int(y.sum()), int((1 - y).sum()))
    if k < 2: return 0.5
    rng = np.random.default_rng(seed); f = np.empty(len(y), int)
    for c in (0, 1): i = rng.permutation(np.where(y == c)[0]); f[i] = np.arange(len(i)) % k
    s = np.empty(len(y))
    for j in range(k): s[f == j] = fit(X[f != j], y[f != j], C, cw).predict_proba(X[f == j])[:, 1]
    o = np.argsort(-s); tp = np.cumsum(y[o]); F = 2 * tp / (np.arange(1, len(y) + 1) + y.sum()); b = int(np.argmax(F))
    return float((s[o][b] + s[o][b + 1]) / 2) if b + 1 < len(y) else float(s[o][b])

def pick(X, y, qv, strat, n, seed, C, cw):
    """indices into the pool; y is read only for picked rows. Returns {n: indices} for every n up to the largest one."""
    rng = np.random.default_rng([seed, 7]); N = len(X); out = {}; n = max(n) if isinstance(n, tuple) else n
    sim = X @ qv; order = np.argsort(-sim); rnd = rng.permutation(N)
    if strat == "random": return {k: rnd[:k] for k in NS if k <= n}
    if strat == "search":
        for k in NS:
            if k <= n: a = order[:k // 2]; s = set(a.tolist()); out[k] = np.r_[a, [i for i in rnd if i not in s][:k - k // 2]].astype(int)
        return out
    L = list(order[:10]); s = set(L); L += [i for i in rnd if i not in s][:10]; free = np.ones(N, bool); free[L] = False
    while True:
        if len(L) in NS: out[len(L)] = np.array(L)
        if len(L) >= n: return out
        b = min(10 if len(L) < 200 else 50, n - len(L)); yy = y[L]
        if yy.min() == yy.max():  # only one class so far: go on down the search list, and at random
            new = [i for i in order if free[i]][:b // 2]
        else:
            p = fit(X[L], yy, C, cw).predict_proba(X)[:, 1]; p2 = np.where(free, p, np.nan)
            unc = np.argsort(np.abs(p2 - 0.5)); new = [i for i in unc if free[i]][:b // 2]; s = set(new)
            new += [i for i in np.argsort(-np.where(free, p, -1)) if free[i] and i not in s][:b // 4]
        s = set(new); r = [i for i in rnd if free[i] and i not in s][:b - len(new)]; new += r
        L += new; free[new] = False

def job(a):
    q, m, strat, seed, cfgs, ns = a; X = emb_q(q, m); d = data(q["ds"]); y = labels(q); t = d.test.values
    P = np.where(~t & (y >= 0))[0]; T = np.where(t & (y >= 0))[0]; out = []
    from llmsample import sample
    si, sw = sample(q)
    sel = {}
    for C, cw, th in cfgs:
        if (C, cw) not in sel or strat == "active": sel[(C, cw)] = pick(X[P], y[P], qemb(m)[q["id"]], strat, tuple(ns), seed, C, cw)
        for n in ns:
            L = P[sel[(C, cw)][n]]; yl = y[L]; t0 = time.time(); r = dict(q=q["id"], kind=q["kind"], model=m, strat=strat, seed=seed, n=n, C=C, cw=cw, th=th, npos=int(yl.sum()))
            if yl.min() == yl.max(): st = np.zeros(len(T)); ss = np.zeros(len(si)); thr = 0.5; r["oneclass"] = 1
            else:
                c = fit(X[L], yl, C, cw); thr = 0.5 if th == "half" else cv_threshold(X[L], yl, C, cw, seed)
                r["train_s"] = round(time.time() - t0, 4); t0 = time.time(); st = c.predict_proba(X[T])[:, 1]; r["score_s"] = round(time.time() - t0, 4); ss = c.predict_proba(X[si])[:, 1]
            r["thr"] = round(thr, 4); r["full"] = [round(v, 4) for v in wprf(y[T], st >= thr, np.ones(len(T)))] if "oneclass" not in r else [0, 0, 0]
            r["full_ap"] = round(float(average_precision_score(y[T], st)), 4)
            h = (ss >= thr) if "oneclass" not in r else np.zeros(len(si), bool)
            r["sample"] = [round(v, 4) for v in wprf(y[si], h, sw)]; r["hits"] = "".join("1" if v else "0" for v in h); out.append(r)
    return out

def run(jobs, fn):
    """jobs are saved in groups; a restart goes on with the next group"""
    p = f"{W}/out/{fn}.part"; done = set()
    if os.path.exists(p): done = {(x["q"], x["model"], x["strat"], x["seed"]) for x in map(json.loads, open(p))}
    todo = [j for j in jobs if (j[0]["id"], j[1], j[2], j[3]) not in done]; g = int(os.environ.get("PROCS", "12")) * 2
    with ProcessPoolExecutor(g // 2) as ex:
        for b in range(0, len(todo), g):
            R = [x for r in ex.map(job, todo[b:b + g]) for x in r]
            with open(p, "a") as f: f.write("".join(json.dumps(x) + "\n" for x in R))
            if b + g < len(todo) and _over():
                ex.shutdown(); pause_point()
    os.rename(p, f"{W}/out/{fn}"); print("DONE", fn, flush=True)
def _over(): import common; return common._B and time.time() - common._T0 > common._B

def negation(F):
    """5-fold cross-validation by pair, inside each language, and English -> Hebrew"""
    d = data("negation"); out = open(f"{W}/out/learn_negation.jsonl", "w"); C, cw, th = F["learn"]["random"]
    for m in F["models"]:
        X = emb("negation", m); y = d.y.values; pr = d["pair"].values
        for name, tr, te in (("en", "en", "en"), ("he", "he", "he"), ("en->he", "en", "he"), ("both", "enhe", "enhe")):
            A = np.array([l in tr for l in d.lang]); B = np.array([l in te for l in d.lang])
            for seed in range(5):
                rng = np.random.default_rng(seed); u = sorted(set(pr[A])); u = [u[i] for i in rng.permutation(len(u))]; f = {p: i % 5 for i, p in enumerate(u)}
                s = np.full(len(y), np.nan); h = np.zeros(len(y), bool)
                for k in range(5 if tr == te else 1):
                    if tr == te: a = np.array([A[i] and f[pr[i]] != k for i in range(len(y))]); b = np.array([B[i] and f.get(pr[i]) == k for i in range(len(y))])
                    else: a, b = A, B
                    c = fit(X[a], y[a], C, cw); t = 0.5 if th == "half" else cv_threshold(X[a], y[a], C, cw, seed); s[b] = c.predict_proba(X[b])[:, 1]; h[b] = s[b] >= t
                b = ~np.isnan(s); po = np.array([s[(pr == p) & (y == 1)][0] > s[(pr == p) & (y == 0)][0] for p in sorted(set(pr[b]))])
                out.write(json.dumps(dict(model=m, set=name, seed=seed, prf=[round(v, 4) for v in wprf(y[b], h[b], np.ones(b.sum()))], acc=round(float((h[b] == y[b]).mean()), 4), pair_order=round(float(po.mean()), 4))) + "\n")

def matches(F):
    from matches_map import MAP
    from collections import Counter
    out = open(f"{W}/out/matches.jsonl", "w"); C, cw, th = F["learn"]["random"]
    for m in F["models"]:
        for e in MAP:
            L = [json.loads(l) for l in open(f"{os.environ['VAI_PACK']}/{e['concept']}.jsonl", encoding="utf-8")]; L = [x for x in L if x["type"] == "example"]
            k = data("concepts"); ix = {t: i for i, t in enumerate(k.text)}; Xc = emb("concepts", m)[[ix[x["text"]] for x in L]]; yc = np.array([x["label"] == "positive" for x in L], int)
            q = dict(id="m", ds=e["ds"], pos=e["pos"], ignore=e["ignore"]); y = labels(q); t = data(e["ds"]).test.values; X = emb(e["ds"], m); T = np.where(t & (y >= 0))[0]; PO = np.where(~t & (y >= 0))[0]
            c = fit(Xc, yc, C, cw); s = c.predict_proba(X[T])[:, 1]; o = np.ones(len(T)); th_ = cv_threshold(Xc, yc, C, cw) if th == "cv" else 0.5
            L2 = [(lab[0], h) for lab, h, yy in zip(data(e["ds"])["labels"].values[T], s >= th_, y[T]) if yy == 0]; fp = Counter(a for a, h in L2 if h)
            r = dict(concept=e["concept"], ds=e["ds"], border=e["border"], model=m, share=round(float(y[T].mean()), 4), npos=int(y[T].sum()), thr=round(th_, 3),
                     prf=[round(v, 4) for v in wprf(y[T], s >= th_, o)], prf_half=[round(v, 4) for v in wprf(y[T], s >= .5, o)], ap=round(float(average_precision_score(y[T], s)), 4), false_from=fp.most_common(6))
            z = []
            for seed in range(5):
                i = PO[pick(X[PO], y[PO], X[PO][0], "random", 200, seed, C, cw)[200]]
                if y[i].min() == y[i].max(): z.append(0.0); continue
                z.append(wprf(y[T], fit(X[i], y[i], C, cw).predict_proba(X[T])[:, 1] >= (cv_threshold(X[i], y[i], C, cw, seed) if th == "cv" else .5), o)[2])
            r["learn_random200_f1"] = round(float(np.mean(z)), 4); out.write(json.dumps(r) + "\n"); print(r["concept"], r["ds"], m, r["prf"], r["ap"], flush=True)

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "dev":
        cf = [(C, cw, th) for C in (1, 10, 100) for cw in (None, "balanced") for th in ("half", "cv")]
        run([(q, m, s, seed, cf, (200,)) for m in ("potion", "minilm") for q in Q if q["kind"] == "dev" for s in ("random", "search", "active") for seed in range(5)], "learn_dev.jsonl")
    if mode == "main":
        F = json.load(open("frozen.json"))
        for m in F["models"]:
            fn = f"learn_{m}.jsonl"
            if not os.path.exists(f"{W}/out/{fn}"):
                run([(q, m, s, seed, [tuple(F["learn"][s])], (200,)) for q in Q if q["id"] in KEEP for s in ("random", "search", "active") for seed in range(5)], fn)
    if mode == "longdev":  # after the verdict: four ways to treat long texts, on the development questions only, 10,000 complaints
        D = [dict(q, ds="cfpb10k") if q["ds"] == "cfpb" else q for q in Q if q["kind"] == "dev"]
        F = json.load(open("frozen.json"))
        run([(q, m, "active", seed, [tuple(F["learn"]["active"])], (200,)) for m in ("minilm", "granite", "minilm_mean", "minilm_best") for q in D for seed in range(5)], "longdev.jsonl")
    if mode == "int8":
        F = json.load(open("frozen.json"))
        run([(q, "minilm8", "active", seed, [tuple(F["learn"]["active"])], (200,)) for q in Q if q["id"] in ("B3_not_arrived", "B4_unknown_tx", "A4_shipping") for seed in range(5)], "int8.jsonl")
    if mode == "confirm":  # q11 and q12, with the setting frozen before
        F = json.load(open("frozen.json")); G = json.load(open("frozen_long.json"))
        run([(q, m, "active", seed, [tuple(F["learn"]["active"])], (200, 1000)) for m in dict.fromkeys(["minilm", G["model"]]) for q in Q if q["id"] in ("F3_bank_account", "F4_credit_card") for seed in range(5)], "confirm.jsonl")
    if mode == "sizes":  # 50 and 1,000 examples, main way only: learn.py sizes <model>
        F = json.load(open("frozen.json")); m = sys.argv[2]
        run([(q, m, "active", seed, [tuple(F["learn"]["active"])], (50, 200, 1000)) for q in Q if q["id"] in KEEP for seed in range(5)], f"sizes_{m}.jsonl")
    if mode == "spread":  # as sizes, with the setting of the library: learn.py spread <model>
        m = sys.argv[2]; run([(q, m, "active", seed, [("spread", "balanced", "half")], (50, 200, 1000)) for q in Q if q["id"] in KEEP for seed in range(5)], f"spread_{m}.jsonl")
    if mode in ("negation", "matches"): dict(negation=negation, matches=matches)[mode](json.load(open("frozen.json")))
