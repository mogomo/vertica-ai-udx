"""Test A, step 3: do the C++ vectors match the original model, and what does int8 cost?

Usage: quality.py MODELS_DIR VARIANTS_DIR TOK_DIR BUILD_DIR WORK_DIR OUT_JSON LOCK
The shared CPU lock is given up between models, so that speed runs of other jobs can come in between.
Reference: sentence-transformers (PyTorch, fp32) for the transformer models, the model2vec package for the static ones.
"""
import json, os, subprocess, sys
import numpy as np
from scipy.stats import spearmanr
from cpulock import hold

models, variants, tokd, build, work, outj, lockf = map(os.path.abspath, sys.argv[1:8])
os.makedirs(work, exist_ok=True)
gold = json.load(open(f"{tokd}/gold.json"))
CLASSES = ("short", "medium", "long")
QSETS = ("stsb_a", "stsb_b", "bele_heb_q", "bele_heb_d")
EMB = {"paraphrase-multilingual-MiniLM-L12-v2": "mean", "granite-embedding-97m-multilingual-r2": "cls"}
PAD = {"granite-embedding-97m-multilingual-r2": 179935}
DOC = {"multilingual-e5-small": "passage: "}


turn = None


def next_piece():
    """Give the shared lock up and queue for it again: one piece per model, about 1-2 minutes each."""
    global turn
    if turn:
        turn.__exit__(None, None, None)
    turn = hold(lockf, False)
    turn.__enter__()


def load(p):
    h = np.fromfile(p, "<i4", 2)
    return np.fromfile(p, "<f4", offset=8).reshape(h[0], h[1])


def run(model_file, name, pool, toks, batch=32):
    p = f"{work}/v.bin"
    subprocess.run([f"{build}/ort_bench", "--model", model_file, "--tokens", f"{tokd}/{name}.{toks}.bin", "--pool", pool, "--pad", str(PAD.get(name, 1)),
                    "--batch", str(batch), "--intra", "6", "--cpus", "0,1,3,6,8,10", "--dump", p], check=True)
    v = load(p)
    os.remove(p)
    return v


def ndcg10(q, d, rel):
    s = q @ d.T
    top = np.argsort(-s, axis=1, kind="stable")[:, :10]
    r = []
    for t, g in zip(top, rel):
        g = set(g)
        dcg = sum(1 / np.log2(i + 2) for i, x in enumerate(t) if x in g)
        r.append(dcg / sum(1 / np.log2(i + 2) for i in range(min(10, len(g)))))
    return float(np.mean(r))


def quality(v):
    return {"stsb_en_spearman": float(spearmanr((v["stsb_a"] * v["stsb_b"]).sum(1), gold["stsb"]).statistic),
            "belebele_he_ndcg10": ndcg10(v["bele_heb_q"], v["bele_heb_d"], gold["bele_heb"])}


def cos(a, b):
    c = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    return {"mean": float(c.mean()), "p1": float(np.percentile(c, 1)), "min": float(c.min())}


res = {}
texts = {c: json.load(open(f"{tokd}/texts_{c}.json")) for c in CLASSES}
from sentence_transformers import SentenceTransformer
import torch
torch.set_num_threads(16)
for name, pool in EMB.items():
    r = res[name] = {}
    next_piece()
    st = SentenceTransformer(f"{models}/{name}", device="cpu", model_kwargs={"dtype": torch.float32})
    st.max_seq_length = 512
    sub = 128   # texts per class for the comparison with PyTorch
    ref = {}
    for c in CLASSES:
        ref[c] = st.encode([DOC.get(name, "") + t for t in texts[c][:sub]], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    del st
    files = {"fp32": f"{models}/{name}/onnx/model.onnx", "int8": f"{variants}/{name}.int8.onnx"}
    base = None
    for tag, f in files.items():
        v = {c: run(f, name, pool, c) for c in CLASSES}
        q = {s: run(f, name, pool, s) for s in QSETS}
        x = r[tag] = {"quality": quality(q)}
        x["cos_to_pytorch"] = {c: cos(v[c][:sub], ref[c]) for c in CLASSES}
        if base is None:
            base = (v, q)
        else:
            x["cos_to_fp32"] = {c: cos(v[c], base[0][c]) for c in CLASSES}
        # dynamic int8 takes its scale from the whole batch: does a text get the same vector alone and in a batch?
        x["cos_batch1_vs_batch32_short"] = cos(run(f, name, pool, "short", 1), v["short"])
        print(name, tag, json.dumps(x), flush=True)
        json.dump(res, open(outj, "w"), indent=1)

from model2vec import StaticModel
for name in ("potion-multilingual-128M",):
    m = StaticModel.from_pretrained(f"{models}/{name}")
    def srun(s):
        p = f"{work}/v.bin"
        subprocess.run([f"{build}/static_bench_v3", "--model", f"{models}/{name}/model.safetensors", "--tokens", f"{tokd}/{name}.{s}.bin", "--dump", p], check=True)
        v = load(p); os.remove(p)
        return v
    x = {"cos_to_model2vec": {}}
    for c in CLASSES:
        a, b = srun(c), m.encode(texts[c])
        ok = np.linalg.norm(b, axis=1) > 0
        x["cos_to_model2vec"][c] = {**cos(a[ok], b[ok]), "zero_vectors": int((~ok).sum())}
    x["quality"] = quality({s: srun(s) for s in QSETS})
    res[name] = {"fp32": x}
    print(name, json.dumps(x), flush=True)
# reranker: C++ fp32 against PyTorch, int8 against fp32, on the first 256 (question, passage) pairs of medium length
next_piece()
from sentence_transformers import CrossEncoder
name = "multilingual-reranker-small"
PAD[name] = 0
a = run(f"{models}/{name}/onnx/model.onnx", name, "none", "medium", 8)[:256, 0]
b = run(f"{variants}/{name}.int8.onnx", name, "none", "medium", 8)[:256, 0]
pairs = json.load(open(f"{tokd}/pairs_medium.json"))[:64]
ce = CrossEncoder(f"{models}/{name}", device="cpu", max_length=512, model_kwargs={"dtype": torch.float32})
ref = ce.predict(pairs, batch_size=8, activation_fn=torch.nn.Identity(), show_progress_bar=False)
sig = lambda x: 1 / (1 + np.exp(-x))
res[name] = {"fp32_vs_pytorch_max_logit_diff": float(np.abs(a[:64] - ref).max()), "int8_vs_fp32": {"pearson": float(np.corrcoef(a, b)[0, 1]), "spearman": float(spearmanr(a, b).statistic),
             "mean_abs_sigmoid_diff": float(np.abs(sig(a) - sig(b)).mean())}}
print(name, res[name], flush=True)
json.dump(res, open(outj, "w"), indent=1)
print("DONE")
