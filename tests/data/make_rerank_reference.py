"""Reference for tests/engine/test_rerank.cpp and tests/sql/rerank.sh: token ids of the tokenizers package and outputs of ONNX Runtime in Python.

  make_rerank_reference.py MODEL.onnx tokenizer.json reference_rerank.txt.gz [PAIRS.json]

MODEL.onnx: the original file, third_party/download/rerank.original.onnx. PAIRS.json: a list of [query, passage]; default: the texts below, every
query with every passage. One row per pair, fields end with 0x01, rows with 0x02: id, query, passage, score, token ids, output of the model.
"""
import gzip, json, sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

QUERIES = ["Where is my parcel?", "How do I get my money back?", "How long is the warranty?", "  the printer\n does not print ", "איך מקבלים החזר כספי?", "איפה החבילה שלי?",
           "Wie lange gilt die Garantie?", "退款需要多长时间?", "x"]
PASSAGES = ["You can follow your parcel with the number in the e-mail. It arrives within three working days.",
            "Refunds: send the product back within 30 days, and we return the full price to your card within a week.",
            "The warranty covers defects for two years from the day of the purchase. It does not cover damage by water.",
            "If the printer does not print, switch it off for ten seconds.\r\n\r\n\r\nThen check the cable\tand the paper.",
            "החזר כספי: אפשר להחזיר את המוצר בתוך 30 יום, והכסף חוזר לכרטיס האשראי בתוך שבוע.", "החבילה מגיעה בתוך שלושה ימי עסקים. אפשר לעקוב אחריה באתר.",
            "Die Garantie gilt zwei Jahre ab dem Kauf.", "退款将在七个工作日内退回到您的银行卡。", "Our office is closed on Sunday. ☎️ 👨‍👩‍👧 <b>Thank you!</b>", "e\u0301 \u2581\u2581 a\u00a0b \U0001f9ff\U000e0041\u0378 [@BOS@] <eos>",
            "We test the machines every day, and we write down what we find. " * 60]

model, tokenizer, out = sys.argv[1:4]
pairs = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else [[q, p] for q in QUERIES for p in PASSAGES]
T = Tokenizer.from_file(tokenizer)
T.no_padding()
T.enable_truncation(512, strategy="only_second")
o = ort.SessionOptions()
o.intra_op_num_threads = 1
S = ort.InferenceSession(model, o, providers=["CPUExecutionProvider"])


def run(pair):
    ids = T.encode(*pair).ids
    return ids, float(S.run(None, {"input_ids": np.array([ids], np.int64), "attention_mask": np.ones((1, len(ids)), np.int64)})[0][0, 0])


with ThreadPoolExecutor(8) as ex, gzip.GzipFile(out, "wb", mtime=0) as f:
    for i, ((q, p), (ids, x)) in enumerate(zip(pairs, ex.map(run, pairs))):
        f.write("\x01".join([str(i), q, p, f"{1 / (1 + np.exp(-x)):.9g}", " ".join(map(str, ids)), f"{x:.9g}"]).encode() + b"\x02")
print(len(pairs), "pairs")
