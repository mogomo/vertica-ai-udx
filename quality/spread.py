"""How strong should learn be regularised for vectors that lie close together? C = c0 / spread, spread = mean squared distance of the examples to their mean.
Development data only: the questions of kind dev without the long complaints, categories on rows that no other test uses, CLINC150 for texts that fit no category.
spread.py MODEL   prints one line per c0; "fixed" is C = 10, the setting until 2026-12-27."""
import sys, json, warnings, numpy as np
from concurrent.futures import ProcessPoolExecutor
from sklearn.linear_model import LogisticRegression
from common import *
warnings.filterwarnings("ignore"); m = sys.argv[1] if __name__ == "__main__" else None
def spread(X): return float(((X - X.mean(0)) ** 2).sum(1).mean())
def fit(X, y, c0): return LogisticRegression(C=10 if c0 == "fixed" else c0 / spread(X), class_weight="balanced", max_iter=2000).fit(X, y)
def yesno(a):
    q, m, c0, seed = a; X = emb(q["ds"], m); y = labels(q); t = data(q["ds"]).test.values; P = np.where(~t & (y >= 0))[0]; T = np.where(t & (y >= 0))[0]; XP, yP = X[P], y[P]
    order = np.argsort(-(XP @ qemb(m)[q["id"]])); rnd = np.random.default_rng([seed, 7]).permutation(len(P)); L = list(order[:10]); s = set(L); L += [i for i in rnd if i not in s][:10]; free = np.ones(len(P), bool); free[L] = False; out = {}
    while True:
        one = yP[L].min() == yP[L].max(); c = None if one else fit(XP[L], yP[L], c0)
        if len(L) in (50, 200):
            p = np.zeros(len(T)) if one else c.predict_proba(X[T])[:, 1]; out[len(L)] = (wprf(y[T], p >= .5, np.ones(len(T)))[2], float(((p > .4) & (p < .6)).mean()))
        if len(L) == 200: return c0, out
        if one: new = [i for i in order if free[i]][:5]
        else:
            p = c.predict_proba(XP)[:, 1]; new = [i for i in np.argsort(np.abs(p - .5)) if free[i]][:5]; s = set(new); new += [i for i in np.argsort(-p) if free[i] and i not in s][:2]
        s = set(new); new += [i for i in rnd if free[i] and i not in s][:10 - len(new)]; L += new; free[new] = False
def categories(a):
    ds, m, c0, seed, per = a; d = data(ds); X = emb(ds, m); lab = np.array([l[0] for l in d["labels"]]); lab = np.array([x.split("_")[0] for x in lab]) if ds.startswith("massive") else lab
    rng = np.random.default_rng([seed, 99]); names, n = np.unique(lab[lab != "oos"], return_counts=True); K = rng.choice(names[n >= 60], 10, replace=False)
    L = np.concatenate([rng.choice(np.where((lab == k) & ~d.test.values)[0], per, replace=False) for k in K]); T = np.where(np.isin(lab, K) & d.test.values)[0]; T = rng.permutation(T)[:1000]
    c = fit(X[L], lab[L], c0); p = c.predict_proba(X[T]); ok = c.classes_[p.argmax(1)] == lab[T]; keep = p.max(1) >= .5; r = [ok.mean(), keep.mean(), ok[keep].mean() if keep.any() else 0]
    if ds == "clinc": O = np.where(lab == "oos")[0]; N = rng.permutation(np.where(~np.isin(lab, K) & (lab != "oos"))[0])[:800]; r += [(c.predict_proba(X[O]).max(1) < .5).mean(), (c.predict_proba(X[N]).max(1) < .5).mean()]
    return c0, ds, per, r
if __name__ == "__main__":
    G = ["fixed", 3, 7.5, 20, 50]; D = [q for q in Q if q["kind"] == "dev" and q["ds"] != "cfpb"]; print(m, "spread:", {ds: round(spread(emb(ds, m)[:3000]), 3) for ds in ("banking", "abcd", "clinc", "massive_he")}, "questions:", [q["id"] for q in D], flush=True)
    with ProcessPoolExecutor(18) as ex:
        A = list(ex.map(yesno, [(q, m, c, s) for c in G for q in D for s in range(3)])); C = list(ex.map(categories, [(ds, m, c, s, per) for c in G for ds in ("banking", "abcd", "clinc", "massive_he", "massive_en") for s in range(3) for per in (5, 20)]))
    for g in G:
        a = [x for c, x in A if c == g]; f = lambda k, j: round(100 * float(np.mean([x[k][j] for x in a])), 1); s = f"c0={g}: yes/no F1 50: {f(50, 0)} 200: {f(200, 0)}, near 0.5: {f(200, 1)}% |"
        for per in (5, 20): r = np.mean([x[3][:3] for x in C if x[0] == g and x[2] == per], 0) * 100; s += f" {per} per category: right {r[0]:.1f}, at least 0.5: {r[1]:.1f}, right among them {r[2]:.1f} |"
        o = np.mean([x[3][3:] for x in C if x[0] == g and x[1] == "clinc" and x[2] == 20], 0) * 100; print(s, f"CLINC refused: outside {o[0]:.1f}, other topics {o[1]:.1f}", flush=True)
