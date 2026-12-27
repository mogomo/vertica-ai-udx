#!/usr/bin/env python3
"""Compare the C++ tokenizer with the Hugging Face 'tokenizers' package, id by id.

Usage: exact_test.py TOK_CLI CORPUS_DIR OUT.json TOKENIZER.json [TOKENIZER.json ...]
Text sets: the corpus, every Unicode code point, random Unicode, random bytes, long texts.
Exit code 1 if anything differs.
"""
import collections
import glob
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
import tokenizers

SEED = 20261227
RANDOM_TEXTS = int(os.environ.get("RANDOM_TEXTS", 200000))


def corpus(directory):
    texts = []
    for path in sorted(glob.glob(directory + "/*.jsonl")):
        with open(path) as f:
            texts += [json.loads(line) for line in f]
    return texts


def code_points():
    """Every code point: alone, between letters, and before a combining mark, 16 to a text."""
    chars = [chr(c) for c in range(0x110000) if not 0xD800 <= c < 0xE000]
    groups = [chars[i:i + 16] for i in range(0, len(chars), 16)]
    return (["a ".join(g) for g in groups] + ["x" + "\u0301".join(g) for g in groups]
            + ["".join(g) for g in groups] + [" ".join(g) for g in groups])


def random_texts(count, words, added):
    rng = random.Random(SEED)
    blocks = [(0x20, 0x7E), (0x00, 0xFF), (0x100, 0x24F), (0x300, 0x36F), (0x370, 0x52F), (0x590, 0x6FF),
              (0x700, 0x8FF), (0x900, 0xDFF), (0xE00, 0xEFF), (0xF00, 0x109F), (0x1100, 0x11FF),
              (0x1200, 0x1AFF), (0x1B00, 0x1CFF), (0x1D00, 0x1FFF), (0x2000, 0x206F), (0x20D0, 0x2BFF),
              (0x3000, 0x33FF), (0x4E00, 0x9FFF), (0xA000, 0xABFF), (0xAC00, 0xD7FF), (0xF900, 0xFFFF),
              (0x10000, 0x11FFF), (0x1D100, 0x1D7FF), (0x1F1E6, 0x1F1FF), (0x1F300, 0x1FAFF),
              (0x20000, 0x323AF), (0xE0000, 0xE01FF), (0x10FF00, 0x10FFFF)]
    # Characters that change how their neighbours are treated.
    tricky = ("\u200d\u200c\u200b\ufeff\u00ad\r\n\t\v\f\x85\xa0\u3000\u2028\u2581\u0600\u0605\u06dd\u094d\u0915"
              "\u0958\u09cd\u0995\u0301\u0327\u0345\u0338\u20dd\u302e\u1100\u1161\u11a8\uac00\uac01\U0001f1ee"
              "\U0001f1f1\U0001f468\U0001f3fd\u2764\ufe0f\u00a9\u0130\u01c5\u00df\ufb01\ufdfa\u2126\u212b\u0340"
              "\u0344\u0e33\u0eb3\u0f73\u0f77\u1e9e\u3099\u309a\u304b\uff76\uff9e\u0000\u0001\x7f\ufffd\uffff _#")

    def char():
        kind = rng.random()
        if kind < 0.45:
            return rng.choice(tricky)
        low, high = rng.choice(blocks) if kind < 0.95 else (0, 0x10FFFF)
        c = rng.randint(low, high)
        return "?" if 0xD800 <= c < 0xE000 else chr(c)

    texts = []
    for _ in range(count):
        parts = []
        for _ in range(rng.randint(1, 12)):
            kind = rng.random()
            if kind < 0.6:
                parts.append("".join(char() for _ in range(rng.randint(1, 8))))
            elif kind < 0.9:
                parts.append(rng.choice(words))
            else:
                parts.append(rng.choice(added))
            parts.append(rng.choice(["", " ", "", "  "]))
        texts.append("".join(parts))
    return texts


def random_bytes(count, texts):
    """Text with damaged bytes, as bytes."""
    rng = random.Random(SEED + 1)
    out = []
    for _ in range(count):
        b = bytearray(rng.choice(texts).encode()[:200])
        for _ in range(rng.randint(1, 6)):
            at = rng.randint(0, len(b))
            b[at:at + rng.randint(0, 2)] = bytes(rng.randint(0, 255) for _ in range(rng.randint(0, 4)))
        out.append(bytes(b))
    return out


def run_cpp(cli, tokenizer, texts, max_tokens=0, special=1, pair=0):
    with tempfile.TemporaryDirectory() as d:
        with open(d + "/in", "wb") as f:
            for t in texts:
                f.write(struct.pack("<I", len(t)) + t)
        subprocess.run([cli, "encode", tokenizer, d + "/in", d + "/out", str(max_tokens), str(special),
                        str(pair), "8"], check=True)
        data = np.fromfile(d + "/out", dtype=np.uint32)
    rows, at = [], 0
    while at < len(data):
        n = int(data[at])
        assert n != 0xFFFFFFFF, "the C++ tokenizer returned an error"
        rows.append((data[at + 1:at + 1 + n], data[at + 1 + n:at + 1 + 2 * n]))
        at += 1 + 2 * n
    return rows


def compare(cli, path, hf, name, texts, max_tokens=0, special=1, pair=0):
    raw = [t if isinstance(t, bytes) else t.encode() for t in texts]
    decoded = [t.decode("utf-8", "replace") for t in raw]
    if pair:
        decoded = list(zip(decoded[::2], decoded[1::2]))
        raw = raw[:2 * len(decoded)]
    if max_tokens:
        hf.enable_truncation(max_tokens)
    else:
        hf.no_truncation()
    ours = run_cpp(cli, path, raw, max_tokens, special, pair)
    assert len(ours) == len(decoded)
    tokens, bad = 0, []
    for start in range(0, len(decoded), 5000):
        batch = decoded[start:start + 5000]
        for i, e in enumerate(hf.encode_batch(batch, add_special_tokens=bool(special)), start):
            ids, types = ours[i]
            tokens += len(e.ids)
            if e.ids != ids.tolist() or e.type_ids != types.tolist():
                bad.append({"text": repr(decoded[i])[:400], "hf": e.ids[:60], "ours": ids.tolist()[:60]})
    result = {"set": name, "max_tokens": max_tokens, "special": special, "pair": pair,
              "texts": len(decoded), "tokens": tokens, "different": len(bad), "examples": bad[:20]}
    print(f"  {name:12} max={max_tokens:<4} special={special} pair={pair} texts={len(decoded):<8} "
          f"tokens={tokens:<10} different={len(bad)}", flush=True)
    for b in bad[:3]:
        print("     ", b, flush=True)
    return result


def main():
    cli, directory, out = sys.argv[1:4]
    texts = corpus(directory)
    words = [w for t in texts[::50] for w in t.split()[:20]] or ["word"]
    report = {"tokenizers": tokenizers.__version__, "seed": SEED, "tokenizer": {}}
    print("tokenizers", tokenizers.__version__, "corpus texts", len(texts), flush=True)
    for path in sys.argv[4:]:
        print(path, flush=True)
        start = time.time()
        hf = tokenizers.Tokenizer.from_file(path)
        hf.no_padding()
        with open(path) as f:
            added = [t["content"] for t in json.load(f)["added_tokens"]]
        added += [" " + a + " " for a in added]
        rand = random_texts(RANDOM_TEXTS, words, added)
        mixed = random.Random(SEED).sample(texts, min(40000, len(texts))) + rand[:20000]
        random.Random(SEED).shuffle(mixed)
        long_texts = [" ".join(texts[i::40]) for i in range(8)] + ["".join(texts[i::40]) for i in range(8)]
        results = [
            compare(cli, path, hf, "corpus", texts),
            compare(cli, path, hf, "corpus", texts, max_tokens=128),
            compare(cli, path, hf, "code points", code_points()),
            compare(cli, path, hf, "random", rand),
            compare(cli, path, hf, "random", rand, max_tokens=9, special=0),
            compare(cli, path, hf, "bad bytes", random_bytes(RANDOM_TEXTS // 4, texts)),
            compare(cli, path, hf, "long", long_texts),
            compare(cli, path, hf, "long", long_texts, max_tokens=512),
            compare(cli, path, hf, "pairs", mixed, max_tokens=33, pair=1),
            compare(cli, path, hf, "pairs", mixed, max_tokens=64, pair=1),
            compare(cli, path, hf, "pairs", mixed, pair=1),
        ]
        report["tokenizer"][path] = results
        print(f"  {time.time() - start:.0f} s", flush=True)
    with open(out, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    total = collections.Counter()
    for results in report["tokenizer"].values():
        for r in results:
            total["texts"] += r["texts"]
            total["different"] += r["different"]
    print("total", dict(total))
    return total["different"] > 0


if __name__ == "__main__":
    sys.exit(main())
