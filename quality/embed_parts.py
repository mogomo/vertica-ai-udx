"""embed_parts.py <dataset...>: splits every text into parts of 126 word pieces (MiniLM reads 128 with its two marks) and embeds each part.
Writes data/parts_<dataset>.npz with emb and row. Restartable."""
import sys, os, numpy as np, torch
from common import W, M, EMB, data, pause_point
from sentence_transformers import SentenceTransformer
torch.set_num_threads(int(os.environ.get("THREADS", "12")))
m = SentenceTransformer(f"{M}/{EMB['minilm']}", device="cpu", trust_remote_code=False, model_kwargs={"dtype": torch.float32}); tok = m.tokenizer
for ds in sys.argv[1:]:
    o = f"{W}/data/parts_{ds}.npz"
    if os.path.exists(o): continue
    T, R = [], []
    for i, t in enumerate(data(ds).text):
        f = [x for x in tok(t, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False)["offset_mapping"] if x[1] > x[0]]
        for j in range(0, max(len(f), 1), 126):
            c = f[j:j + 126]; T.append(t[c[0][0]:c[-1][1]] if c else t); R.append(i)
    s = sorted(range(len(T)), key=lambda i: len(T[i])); parts = []; print(ds, len(data(ds)), "texts", len(T), "parts", flush=True)
    for j in range(0, len(T), 256):
        p = f"{o}.{j}.part.npy"; parts.append(p)
        if not os.path.exists(p):
            z = np.asarray(m.encode([T[i] for i in s[j:j + 256]], batch_size=32), np.float32); z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
            np.save(p + ".tmp.npy", z); os.rename(p + ".tmp.npy", p); pause_point()
    z = np.concatenate([np.load(p) for p in parts]); r = np.empty_like(z); r[s] = z; np.savez(o + ".tmp.npz", emb=r, row=np.array(R)); os.rename(o + ".tmp.npz", o)
    for p in parts: os.remove(p)
    print("RESULT parts", ds, flush=True)
