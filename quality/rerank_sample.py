"""Does a reranker improve search with our embeddings? rerank_sample.py LANG(eng_Latn|heb_Hebr|arb_Arab) FILE(onnx name) [QUERIES] [minilm|e5]
Belebele: 488 passages, questions with one right passage each. MiniLM finds the best 20 passages, the reranker puts them into a new order.
Rule fixed before the run: rerank joins version 1 only if nDCG@10 rises by at least 5 points, on average over English and Hebrew.
One pair per call, as the library would do it. VAI_MODELS: folder of the models, BELEBELE_DIR: folder of the data (bench/get_data.sh)."""
import os, sys, json, time, numpy as np, onnxruntime as ort
from concurrent.futures import ThreadPoolExecutor
from tokenizers import Tokenizer
from sentence_transformers import SentenceTransformer
import torch
lang, file, nq = sys.argv[1], sys.argv[2], int((sys.argv + ["150"])[3]); M = os.environ["VAI_MODELS"]; TOP = 20; W = 9; torch.set_num_threads(W)
R = [json.loads(l) for l in open(f"{os.environ['BELEBELE_DIR']}/belebele_{lang}.jsonl", encoding="utf-8")]
P = sorted({r["flores_passage"] for r in R}); ix = {p: i for i, p in enumerate(P)}
R = [R[i] for i in np.random.default_rng(3).permutation(len(R))[:nq]]; Q = [r["question"] for r in R]; g = np.array([ix[r["flores_passage"]] for r in R])
e5 = sys.argv[4:] == ["e5"]; pre = "query: " if e5 else ""; S = SentenceTransformer(f"{M}/" + ("multilingual-e5-small" if e5 else "paraphrase-multilingual-MiniLM-L12-v2"), device="cpu")
V = S.encode([pre + p for p in P], normalize_embeddings=True); q = S.encode([pre + x for x in Q], normalize_embeddings=True)  # the prefix of models/e5-small.model
top = np.argsort(-(q @ V.T), axis=1)[:, :TOP]
B = f"{M}/multilingual-reranker-small"; T = Tokenizer.from_file(f"{B}/tokenizer.json"); T.no_padding(); T.enable_truncation(512)
o = ort.SessionOptions(); o.intra_op_num_threads = 1; X = ort.InferenceSession(f"{B}/onnx/{file}", o, providers=["CPUExecutionProvider"]); names = [i.name for i in X.get_inputs()]
def score(a):
    e = T.encode(Q[a[0]], P[a[1]]); f = dict(input_ids=[e.ids], attention_mask=[e.attention_mask], token_type_ids=[e.type_ids])
    return float(np.ravel(X.run(None, {n: np.array(f[n], np.int64) for n in names})[0])[-1])
pairs = [(i, int(j)) for i in range(len(Q)) for j in top[i]]; t0 = time.time()
with ThreadPoolExecutor(W) as ex: s = np.array(list(ex.map(score, pairs))).reshape(len(Q), TOP)
dt = time.time() - t0; new = np.take_along_axis(top, np.argsort(-s, axis=1, kind="stable"), 1)
def m(t):
    r = np.array([np.where(t[i] == g[i])[0][0] if g[i] in t[i] else 99 for i in range(len(g))]); return np.where(r < 10, 1 / np.log2(r + 2), 0), r == 0
a, b = m(top), m(new); d = a[0] * 0 + b[0] - a[0]; bs = [np.random.default_rng(k).choice(d, len(d)).mean() for k in range(2000)]
print(json.dumps(dict(embed="e5" if e5 else "minilm", lang=lang, file=file, queries=len(Q), passages=len(P), right_in_top20=round(100 * float((top == g[:, None]).any(1).mean()), 1), ndcg10_before=round(100 * a[0].mean(), 1), ndcg10_after=round(100 * b[0].mean(), 1),
  gain=round(100 * d.mean(), 1), low=round(100 * float(np.percentile(bs, 2.5)), 1), high=round(100 * float(np.percentile(bs, 97.5)), 1), first_before=round(100 * a[1].mean(), 1), first_after=round(100 * b[1].mean(), 1), pairs_per_s=round(len(pairs) / dt, 1))))
