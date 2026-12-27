"""embed_int8.py <dataset...>: MiniLM int8 (model_qint8_avx512_vnni.onnx), ONNX Runtime, one text per batch, 128 word pieces, mean pooling.
INT8=e5: the same for multilingual-e5-small, with 512 word pieces (TOKENS=128: fewer) and its prefix; the files are then called emb_<dataset>_e58.npy (or e58s). Several processes with one thread each. Writes data/emb_<dataset>_minilm8.npy and prints the cosine to fp32."""
import sys, os, numpy as np
from concurrent.futures import ProcessPoolExecutor
from common import W, M, EMB, data, emb, pause_point, Q
S = T = None; E5 = os.environ.get("INT8") == "e5"; TOK = int(os.environ.get("TOKENS", "512" if E5 else "128")); KEY = ("e58" if TOK > 128 else "e58s") if E5 else "minilm8"; DIR = f"{M}/{EMB['e5' if E5 else 'minilm']}"
def init():
    global S, T
    import onnxruntime as ort; from tokenizers import Tokenizer
    o = ort.SessionOptions(); o.intra_op_num_threads = 1; S = ort.InferenceSession(f"{DIR}/onnx/model_qint8_avx512_vnni.onnx", o, providers=["CPUExecutionProvider"])
    T = Tokenizer.from_file(f"{DIR}/tokenizer.json"); T.enable_truncation(TOK); T.no_padding()
def one(t):
    e = T.encode("query: " + t if E5 else t); n = len(e.ids); a = dict(input_ids=np.array([e.ids], np.int64), attention_mask=np.ones((1, n), np.int64), token_type_ids=np.zeros((1, n), np.int64))
    h = S.run(None, {i.name: a[i.name] for i in S.get_inputs()})[0][0]; v = h.mean(0); return (v / np.linalg.norm(v)).astype(np.float32)
if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("THREADS", "8")), initializer=init) as ex:
        for ds in sys.argv[1:]:
            o = f"{W}/data/emb_{ds}_{KEY}.npy"
            if os.path.exists(o): continue
            t = [q["text"] for q in Q] if ds == "questions" else data(ds).text.tolist(); parts = []
            for j in range(0, len(t), 2000):
                p = f"{o}.{j}.part.npy"; parts.append(p)
                if not os.path.exists(p):
                    np.save(p + ".tmp.npy", np.array(list(ex.map(one, t[j:j + 2000], chunksize=50)))); os.rename(p + ".tmp.npy", p)
                    if j + 2000 < len(t):
                        import common, time
                        if common._B and time.time() - common._T0 > common._B: ex.shutdown(); pause_point()
            z = np.concatenate([np.load(p) for p in parts]); np.save(o, z); [os.remove(p) for p in parts]
            if E5: print("RESULT int8", KEY, ds, len(z), flush=True); continue
            c = (z * emb(ds, "minilm")).sum(1); print("RESULT int8", ds, "cosine to fp32: lowest %.4f, 1%% %.4f, mean %.4f" % (c.min(), np.percentile(c, 1), c.mean()), flush=True)
