"""embed.py <model key> <dataset...>: writes data/emb_<dataset>_<model>.npy and a line with the time.
Works in saved parts, so that a stopped job continues where it was."""
import sys, time, json, os, numpy as np, torch
from common import W, M, EMB, Q, data, pause_point
torch.set_num_threads(int(os.environ.get("THREADS", "12")))
k = sys.argv[1]; pre = "query: " if k == "e5" else ""
if k == "potion":
    from model2vec import StaticModel
    m = StaticModel.from_pretrained(f"{M}/{EMB[k]}"); f = lambda t: m.encode(t, max_length=None)
else:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(f"{M}/{EMB[k]}", device="cpu", trust_remote_code=False, model_kwargs={"dtype": torch.float32})
    if k != "minilm": m.max_seq_length = 512
    print(k, "max tokens", m.max_seq_length, flush=True)
    f = lambda t: m.encode([pre + x for x in t], batch_size=32)
def norm(z): z = np.asarray(z, np.float32); return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
for ds in sys.argv[2:]:
    o = f"{W}/data/emb_{ds}_{k}.npy"
    if os.path.exists(o): continue
    T = [q["text"] for q in Q] if ds == "questions" else data(ds).text.tolist()
    parts = []; t0 = time.time(); s = sorted(range(len(T)), key=lambda i: len(T[i])); step = 256
    for j in range(0, len(T), step):
        p = f"{o}.{step}.{j}.part.npy"
        parts.append(p)
        if not os.path.exists(p):
            np.save(p + ".tmp.npy", norm(f([T[i] for i in s[j:j + step]]))); os.rename(p + ".tmp.npy", p); pause_point()
    z = np.concatenate([np.load(p) for p in parts]); r = np.empty_like(z); r[s] = z; np.save(o, r)
    for p in parts: os.remove(p)
    dt = time.time() - t0
    print("RESULT", ds, k, len(T), "rows", flush=True)  # no speed here: the machine is shared
