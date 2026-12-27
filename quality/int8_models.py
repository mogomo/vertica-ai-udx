"""8-bit files of an embedding model against the 32-bit one, one text per call as the library does it: int8_models.py NAME=FILE.onnx ... The first is the reference.
Categories (language.py: 20 marks each, 200 rows) and search without rerank (Belebele, 150 questions, 488 passages) in English, Hebrew and Arabic.
VAI_Q, VAI_MODELS as in common.py, BELEBELE_DIR: folder of the data."""
import sys, os, json, time, numpy as np, onnxruntime as ort
from concurrent.futures import ThreadPoolExecutor
from tokenizers import Tokenizer
from sklearn.linear_model import LogisticRegression
from common import *
N = int(os.environ.get("THREADS", "8")); T = Tokenizer.from_file(f"{M}/{EMB['e5']}/tokenizer.json"); T.enable_truncation(512); T.no_padding()
old = data("massive_he"); lab = np.array([l[0].split("_")[0] for l in old.labels]); K = ["alarm", "calendar", "weather", "email", "cooking", "transport", "news", "lists"]
ok = np.isin(lab, K); rng = np.random.default_rng(1); A = np.where(ok & old.test.values)[0]; I = rng.choice(A, 200, replace=False); P = np.where(ok & ~old.test.values)[0]
L = np.concatenate([rng.choice(P[lab[P] == k], min(20, (lab[P] == k).sum()), replace=False) for k in K])
D = {}
for c, b in (("en-US", "eng_Latn"), ("he-IL", "heb_Hebr"), ("ar-SA", "arb_Arab")):
    R = {json.loads(l)["id"]: json.loads(l)["utt"].strip() for l in open(f"{W}/data/massive/1.1/data/{c}.jsonl", encoding="utf-8")}; t = [R[i] for i in old.id.values]
    B = [json.loads(l) for l in open(f"{os.environ['BELEBELE_DIR']}/belebele_{b}.jsonl", encoding="utf-8")]; ps = sorted({r["flores_passage"] for r in B}); ix = {p: i for i, p in enumerate(ps)}
    B = [B[i] for i in np.random.default_rng(3).permutation(len(B))[:150]]; D[c] = [[t[i] for i in L], [t[i] for i in I], ps, [r["question"] for r in B]], np.array([ix[r["flores_passage"]] for r in B])
ref = {}
for a in sys.argv[1:]:
    name, file = a.split("=", 1); o = ort.SessionOptions(); o.intra_op_num_threads = 1; X = ort.InferenceSession(file, o, providers=["CPUExecutionProvider"]); names = [i.name for i in X.get_inputs()]
    def one(t):
        e = T.encode("query: " + t); f = dict(input_ids=[e.ids], attention_mask=[e.attention_mask], token_type_ids=[e.type_ids]); v = X.run(None, {n: np.array(f[n], np.int64) for n in names})[0][0].mean(0); return v / np.linalg.norm(v)
    for c, (texts, g) in D.items():
        with ThreadPoolExecutor(N) as ex: t0 = time.time(); V = [np.array(list(ex.map(one, t))) for t in texts[:2]]; ms = time.time() - t0; V += [np.array(list(ex.map(one, t))) for t in texts[2:]]
        ref.setdefault(c, V); cos = np.concatenate([(x * y).sum(1) for x, y in zip(V, ref[c])])
        right = 100 * (LogisticRegression(C=10, class_weight="balanced", max_iter=1000).fit(V[0], lab[L]).predict(V[1]) == lab[I]).mean()
        r = (-(V[3] @ V[2].T)).argsort(1).argsort(1)[np.arange(len(g)), g]; nd = 100 * np.where(r < 10, 1 / np.log2(r + 2), 0).mean()
        print(f"{name:12s} {c}  categories {right:.1f}  search nDCG@10 {nd:.1f}  cosine to the first: lowest {cos.min():.4f}, mean {cos.mean():.4f}  short texts/s {360 / ms:.0f} with {N} threads", flush=True)
