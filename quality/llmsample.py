"""The fixed test sample of a question: row numbers and weights. Three groups: positives, negatives similar to the question, other negatives."""
import zlib, os, json, numpy as np
from common import W, data, labels, emb, qemb, SEED
_s = {}
def sample(q, small=False):
    """small: 50 rows per group, only for the choice of the LLM prompt"""
    if (q["id"], small) in _s: return _s[q["id"], small]
    base = q["id"][:-3] if q["kind"] == "hebrew" else q["id"]; ds = "massive_en" if q["kind"] == "hebrew" else q["ds"]
    qid = base + "_en" if q["kind"] == "hebrew" else q["id"]  # Hebrew and English use the same rows
    y = labels(q); t = data(q["ds"]).test.values; rng = np.random.default_rng([SEED, zlib.crc32(base.encode())])
    pos = np.where(t & (y == 1))[0]; neg = np.where(t & (y == 0))[0]
    sim = emb(ds, "minilm")[neg] @ qemb("minilm")[qid]; o = neg[np.argsort(-sim, kind="stable")]; c = len(o) // 10
    k = 300 if q["kind"] == "rare" else 150; I, WT = [], []
    for g, n in ((pos, 150), (o[:c], k), (o[c:], k)):
        if small: n = 50
        s = rng.choice(g, min(n, len(g)), replace=False); I.append(s); WT.append(np.full(len(s), len(g) / len(s)))
    fn = f"{W}/data/judged_rows.json"; J = json.load(open(fn)) if os.path.exists(fn) else {}
    if q["id"] in J and not small:  # only a random part of the sample was judged
        for j, g in enumerate((pos, o[:c], o[c:])): I[j] = np.array([r for r in I[j] if r in set(J[q["id"]])]); WT[j] = np.full(len(I[j]), len(g) / len(I[j]))
    _s[q["id"], small] = (np.concatenate(I), np.concatenate(WT)); return _s[q["id"], small]
def subsample(q):
    """about 70 rows from each group of the fixed sample, for the slower zero-shot models"""
    i, w = sample(q); y = labels(q)[i]; rng = np.random.default_rng([SEED, 5]); I, WT = [], []
    for a in [np.where(y == 1)[0]] + [np.where((y == 0) & (w == v))[0] for v in sorted(set(w[y == 0]))]:
        s = rng.choice(a, min(70, len(a)), replace=False); I.append(i[s]); WT.append(w[s] * len(a) / len(s))
    return np.concatenate(I), np.concatenate(WT)
