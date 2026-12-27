#!/usr/bin/env python3
"""Speed on one thread: the C++ tokenizer against the Hugging Face package.

Usage: speed.py TOK_CLI CORPUS_DIR OUT.json TOKENIZER.json [TOKENIZER.json ...]
Run it on a quiet machine. The package runs with encode_batch and one thread, its fastest form.
"""
import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import time

os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import tokenizers  # noqa: E402  (reads the variables above)

SECONDS = 2


def load(directory, prefix, count):
    texts = []
    for name in sorted(os.listdir(directory)):
        if name.startswith(prefix):
            with open(os.path.join(directory, name)) as f:
                texts += [json.loads(line) for line in f]
    random.Random(1).shuffle(texts)
    return texts[:count]


def main():
    cli, directory, out = sys.argv[1:4]
    sets = {"short (MASSIVE)": load(directory, "massive", 20000), "tweets": load(directory, "tweets", 10000),
            "Wikipedia": load(directory, "wiki_", 10000)}
    rows = []
    for path in sys.argv[4:]:
        model = os.path.basename(os.path.dirname(path))
        start = time.perf_counter()
        hf = tokenizers.Tokenizer.from_file(path)
        hf_load = time.perf_counter() - start
        hf.no_padding()
        with tempfile.TemporaryDirectory() as d:
            subprocess.run([cli, "compile", path, d + "/tok"], check=True, stdout=subprocess.DEVNULL)
            for name, texts in sets.items():
                with open(d + "/in", "wb") as f:
                    for t in texts:
                        f.write(struct.pack("<I", len(t.encode())) + t.encode())
                for limit in (0, 128):
                    result = subprocess.run([cli, "speed", d + "/tok", d + "/in", str(limit), str(SECONDS)],
                                            check=True, capture_output=True, text=True).stdout
                    ours = {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", result)}
                    hf.enable_truncation(limit) if limit else hf.no_truncation()
                    count = tokens = 0
                    start = time.perf_counter()
                    while time.perf_counter() - start < SECONDS:
                        for i in range(0, len(texts), 1000):
                            for e in hf.encode_batch_fast(texts[i:i + 1000]):
                                count += 1
                                tokens += len(e.ids)
                    s = time.perf_counter() - start
                    row = {"model": model, "texts": name, "max_tokens": limit,
                           "cpp_texts_per_s": ours["texts_per_s"], "cpp_tokens_per_s": ours["tokens_per_s"],
                           "cpp_MB_per_s": ours["MB_per_s"], "cpp_load_ms": ours["load_ms"],
                           "hf_texts_per_s": round(count / s), "hf_tokens_per_s": round(tokens / s),
                           "hf_load_ms": round(hf_load * 1e3), "ratio": round(ours["texts_per_s"] * s / count, 1)}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    with open(out, "w") as f:
        json.dump({"tokenizers": tokenizers.__version__, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
