"""Which small model helps Arabic? Development rows only: 800 test rows per language that are not among the 200 of the test."""
import sys, json, os, numpy as np, common, torch, time
from common import *
from sklearn.linear_model import LogisticRegression
from sentence_transformers import SentenceTransformer
torch.set_num_threads(5); m = sys.argv[1]; folder, pre, size = {"minilm": (EMB["minilm"], "", 128), "e5": (EMB["e5"], "query: ", 512), "granite": (EMB["granite"], "", 512)}[m]
S = SentenceTransformer(f"{M}/{folder}", device="cpu", model_kwargs={"dtype": torch.float32}); S.max_seq_length = min(size, 128)
old = data("massive_he"); lab = np.array([l[0].split("_")[0] for l in old.labels]); K = ["alarm","calendar","weather","email","cooking","transport","news","lists"]
ok = np.isin(lab, K); rng = np.random.default_rng(1); A = np.where(ok & old.test.values)[0]; used = rng.choice(A, 200, replace=False); rng = np.random.default_rng(77)
T = rng.choice(np.setdiff1d(A, used), 800, replace=False); P = np.where(ok & ~old.test.values)[0]
L = np.concatenate([rng.permutation(P[lab[P] == k])[:100] for k in K]); n_of = np.concatenate([np.arange(min(100, (lab[P] == k).sum())) for k in K])
E = {}
for c in ("en-US", "he-IL", "ar-SA"):
    R = {json.loads(l)["id"]: json.loads(l)["utt"].strip() for l in open(f"{W}/data/massive/1.1/data/{c}.jsonl", encoding="utf-8")}; t = [R[i] for i in old.id.values]
    E[c] = [S.encode([pre + t[i] for i in I], batch_size=32, normalize_embeddings=True) for I in (L, T)]
def acc(X, y, Z): return round(100 * float((LogisticRegression(C=10, class_weight="balanced", max_iter=1000).fit(X, y).predict(Z) == lab[T]).mean()), 1)
for c in E:
    r = {n: acc(E[c][0][n_of < n], lab[L][n_of < n], E[c][1]) for n in (20, 50, 100)}
    r["20 en + 20 own"] = acc(np.r_[E[c][0][n_of < 20], E["en-US"][0][(n_of >= 20) & (n_of < 40)]], np.r_[lab[L][n_of < 20], lab[L][(n_of >= 20) & (n_of < 40)]], E[c][1])
    print(m, c, r, flush=True)
