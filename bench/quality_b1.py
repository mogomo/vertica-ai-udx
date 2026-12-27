"""Test A: int8 quality with batch size 1, where a vector depends only on its own text. Usage: quality_b1.py VARIANTS_DIR TOK_DIR BUILD_DIR WORK_DIR LOCK OUT_JSON"""
import json, os, subprocess, sys
import numpy as np
from scipy.stats import spearmanr
from cpulock import hold

variants, tokd, build, work, lock, outj = map(os.path.abspath, sys.argv[1:7])
gold = json.load(open(f"{tokd}/gold.json"))
M = "paraphrase-multilingual-MiniLM-L12-v2"


def run(s):
    p = f"{work}/b1.bin"
    subprocess.run([f"{build}/ort_bench", "--model", f"{variants}/{M}.int8.onnx", "--tokens", f"{tokd}/{M}.{s}.bin", "--batch", "1", "--intra", "2", "--cpus", "1,3", "--dump", p], check=True)
    h = np.fromfile(p, "<i4", 2)
    v = np.fromfile(p, "<f4", offset=8).reshape(h[0], h[1])
    os.remove(p)
    return v


with hold(lock, False):
    a, b, q, d = (run(s) for s in ("stsb_a", "stsb_b", "bele_heb_q", "bele_heb_d"))
top = np.argsort(-(q @ d.T), axis=1, kind="stable")[:, :10]
nd = [sum(1 / np.log2(i + 2) for i, x in enumerate(t) if x == g[0]) for t, g in zip(top, gold["bele_heb"])]
r = {"stsb_en_spearman": float(spearmanr((a * b).sum(1), gold["stsb"]).statistic), "belebele_he_ndcg10": float(np.mean(nd))}
json.dump({M: {"int8 batch 1": r}}, open(outj, "w"), indent=1)
print(r)
print("DONE")
