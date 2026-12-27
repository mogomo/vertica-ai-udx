"""Shared helpers. VAI_Q = work folder with data/ and out/, VAI_MODELS = folder with the models."""
import os, json, numpy as np, pandas as pd
from questions import Q
W = os.environ.get("VAI_Q", "."); M = os.environ.get("VAI_MODELS", "models")
SEED = 20261227
KEEP = ["B1_fee", "B2_failed", "B3_not_arrived", "B4_unknown_tx", "A1_refund", "A2_login", "A3_website", "A4_shipping", "F1_debt", "F2_mortgage",
        "R1_charged_twice", "R3_competitor", "R7_report_fraud", "H1_calendar_en", "H1_calendar_he"]  # reduced scope, see PROTOCOL.md
EMB = {"potion": "potion-multilingual-128M", "minilm": "paraphrase-multilingual-MiniLM-L12-v2",
       "granite": "granite-embedding-97m-multilingual-r2", "e5": "multilingual-e5-small", "e58": "multilingual-e5-small"}
# minilm8, e58 = 8-bit weights, one text per batch, see embed_int8.py; e58s = at most 128 word pieces
_c = {}
def data(ds):
    if ds not in _c: _c[ds] = pd.read_parquet(f"{W}/data/{ds}.parquet")
    return _c[ds]
def emb(ds, m):
    k = (ds, m)
    if k not in _c: _c[k] = np.load(f"{W}/data/emb_{ds}_{m}.npy")
    return _c[k]
def emb_q(q, m):
    """one vector per row. minilm_mean and minilm_best: the text is split into parts of 126 word pieces; mean of the part vectors, or the
    part that is most similar to the question"""
    if not m.startswith("minilm_"): return emb(q["ds"], m)
    fn = f"{W}/data/parts_{q['ds']}.npz"
    if not os.path.exists(fn): return emb(q["ds"], "minilm")  # data sets with short texts only: one part
    k = (q["ds"], m, q["id"] if m == "minilm_best" else "")
    if k not in _c:
        z = np.load(fn); E, r = z["emb"], z["row"]; n = len(data(q["ds"]))
        if m == "minilm_mean":
            S = np.zeros((n, E.shape[1]), np.float32); np.add.at(S, r, E); _c[k] = S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-9)
        else:
            s = E @ qemb("minilm")[q["id"]]; o = np.lexsort((-s, r)); f = np.unique(r[o], return_index=True)[1]; _c[k] = E[o[f]]
    return _c[k]
def qemb(m):
    m = "minilm" if m.startswith("minilm_") else m
    if ("q", m) not in _c:
        z = np.load(f"{W}/data/emb_questions_{m}.npy"); _c[("q", m)] = {q["id"]: z[i] for i, q in enumerate(Q)}
    return _c[("q", m)]
def labels(q):
    """returns y (1, 0, or -1 for ignored rows)"""
    L = data(q["ds"])["labels"].tolist(); p, g = set(q["pos"]), set(q["ignore"])
    return np.array([1 if p & set(x) else (-1 if g & set(x) else 0) for x in L])
def wprf(y, h, w):
    y = np.asarray(y, bool); h = np.asarray(h, bool)
    tp = w[y & h].sum(); P = w[h].sum(); T = w[y].sum()
    p = tp / P if P else 0.0; r = tp / T if T else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)

import time as _time, sys as _sys
_T0 = _time.time(); _B = float(os.environ.get("VAI_BUDGET", "0"))
def pause_point():
    """call after each saved step: ends this piece when its time is used up, piece.sh starts the next one"""
    if _B and _time.time() - _T0 > _B: print("piece ends", flush=True); _sys.stdout.flush(); os._exit(75)
