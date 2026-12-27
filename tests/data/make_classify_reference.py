"""Turns the results of tools/classify into a reference for tests/engine/test_classify.cpp and tests/sql/classify.sh.

  make_classify_reference.py texts reference_minilm.txt.gz ROWS.json     40 texts of the embedding tests, with ten categories
  then tools/classify/check_input.py (ids of the Python package) and tools/classify/eval_onnx.py (scores of Python ONNX Runtime), then
  make_classify_reference.py join INPUTS.json SCORES.json reference_classify.txt.gz

One row per text, fields end with 0x01, rows with 0x02: id, categories (separated by |), text, answer, probability, token ids, scores.
"""
import gzip, json, sys
import numpy as np

if sys.argv[1] == "texts":
    rows = [r.split("\x01") for r in gzip.open(sys.argv[2], "rt", encoding="utf-8", errors="replace", newline="").read().split("\x02")]
    names = ["printer does not work", "cancellation", "problem is solved", "damaged parcel", "refund", "login problem", "visit of the technician", "wrong invoice", "praise",
             "wants to speak to a person"]
    json.dump({"small": {"labels": names, "gold": [i % 10 for i in range(40)], "texts": [r[1] for r in rows[:40]]}}, open(sys.argv[3], "w"), ensure_ascii=False)
else:
    inputs, scores, n = json.load(open(sys.argv[2])), json.load(open(sys.argv[3])), 0
    with gzip.GzipFile(sys.argv[4], "wb", mtime=0) as f:
        for name, v in inputs.items():
            for text, (ids, _), s in zip(v["texts"], v["inputs"], scores[name]["scores"]):
                s = np.array(s)
                k = int(np.argmax(s))
                p = 1 / np.exp(s - s[k]).sum()
                f.write("\x01".join([str(n), "|".join(v["labels"]), text, v["labels"][k], f"{p:.9g}", " ".join(map(str, ids)), " ".join(f"{x:.9g}" for x in s)]).encode() + b"\x02")
                n += 1
    print(n, "rows")
