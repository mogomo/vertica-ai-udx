"""Compares the C++ input builder with the Python package, id by id. Also writes the ids of the 800 test rows.
Usage: check_input.py MODEL_DIR ROWS.json INPUT_CLI OUT.json

The reference cuts words with tokenizer.json as it is in the model folder. transformers 5 changes the order of two of its cleaning steps
(it strips spaces after the character mapping, not before). That matters only for invisible characters such as U+200D and U+FEFF.
The model was trained with transformers 4.51, which used the file as it is. The 800 rows are compared with both."""
import json, random, struct, subprocess, sys, tempfile, unicodedata
import numpy as np
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from gliner2 import Schema
from gliner2.processor import SchemaTransformer

model, rows, cli, out = sys.argv[1:5]
proc = SchemaTransformer(tokenizer=AutoTokenizer.from_pretrained(model), token_pooling="first")

wrapper = proc._tokenize_cached
raw = Tokenizer.from_file(f"{model}/tokenizer.json")
from_file = lambda s: raw.encode(s, add_special_tokens=False).tokens
proc._tokenize_cached = from_file


def python_input(labels, text, task="answer"):
    r = proc._transform_record({"text": text, "schema": Schema().classification(task, list(labels), multi_label=True, cls_threshold=0.0).build()})
    p = r.schema_special_positions[0]
    return r.input_ids, p[1:]          # p[0] is [P]


R = json.load(open(rows))
groups = {"test rows": [(v["labels"], t) for v in R.values() for t in v["texts"]]}
L = ["Refund Request", "  spaces  around ", "ביטול שירות", "a-b/c", "It's late!", "É"]
hand = ["", ".", "?", " ", "\n", "Hello", "HELLO WORLD!", "mail John.Smith+x@Example.co.uk now", "a@b", "a@b.c", "x@y.z.com.", "@User_1 hi", "@ alone", "https://x.com/a?b=C D",
        "http://", "HTTPS://A", "www.", "www.a", "www. a", "WWW.Site.com,ok", "well-known state-of-the-art -x- --", "a_b_ _c", "50% off", "a.b.c.d.e", "don't can’t", "שלום-עולם מע\"מ צה״ל", "שָׁלוֹם",
        "İstanbul IŞIK", "ΟΔΟΣ ΟΔΟΣ. ΣΑΣ Σ ΑΣ1", "ſ K @ſ kelvin@Ka.com", "日本語のテキスト。", "😀👨‍👩‍👧 ok", "e\u0301te\u0301", "a\u200db\u200cc \u200f \u200b", "tab\tnew\r\nline\x1cfs", "\u00a0nbsp\u3000wide",
        "[SEP_TEXT] [L] [P] <extra_id_5>", "ﬁne ① ½ ²", "x" * 5000, "a." * 2000, "1,234.56 USD", "नमस्ते दुनिया", "ไทยภาษา", "مرحبا بالعالم؟", "\ufeffbom", "a\x00b", "▁meta ▁▁"]
groups["hand-made texts"] = [(L, t) for t in hand]
cp = [c for c in range(1, 0x110000) if unicodedata.category(chr(c)) not in ("Cn", "Cs", "Co")]
groups[f"every assigned character ({len(cp)})"] = [(["a", "b"], " ".join(f"x{chr(c)}Y {chr(c)}" for c in cp[i:i + 100])) for i in range(0, len(cp), 100)]
rng = random.Random(5)
al = list("aB1.-_@%+ /:!?wW") + ["www.", "http://", ".com", " ", "  ", "\u0301", "\u200d", "ש", "É", "ß", "中", "😀", "\n"]
groups["random mixes, without Greek sigma"] = [([rng.choice(L), "x"], "".join(rng.choice(al) for _ in range(rng.randint(1, 40)))) for _ in range(20000)]
res = {}
for g, cases in groups.items():
    enc = lambda s: struct.pack("<I", len(s.encode())) + s.encode()
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/c", "wb").write(b"".join(struct.pack("<I", len(l)) + enc("answer") + b"".join(map(enc, l)) + enc(t) for l, t in cases))
        subprocess.run([cli, f"{model}/tokenizer.json", f"{d}/c", f"{d}/o"], check=True)
        b = open(f"{d}/o", "rb").read()
    at, bad, lens = 0, [], []
    keep = []
    for l, t in cases:
        got = []
        for _ in range(2):
            n = struct.unpack_from("<I", b, at)[0]
            got.append(np.frombuffer(b, "<i8", n, at + 4).tolist()); at += 4 + 8 * n
        want = [list(map(int, x)) for x in python_input(l, t)]
        lens.append(len(want[0])); keep.append(want)
        if got != want: bad.append((t, want[0], got[0]))
    res[g] = dict(cases=len(cases), different=len(bad), tokens_median=int(np.median(lens)), tokens_max=max(lens))
    print(g, res[g], flush=True)
    for t, w, o in bad[:6]:
        k = next((i for i, (x, y) in enumerate(zip(w, o)) if x != y), min(len(w), len(o)))
        print("   ", repr(t[:80]), "first difference at", k, proc.tokenizer.convert_ids_to_tokens(w[max(0, k - 2):k + 4]), proc.tokenizer.convert_ids_to_tokens(o[max(0, k - 2):k + 4]))
    if g == "test rows":
        proc._tokenize_cached = wrapper
        res[g]["different_from_transformers_5"] = sum([list(map(int, x)) for x in python_input(l, t)] != w for (l, t), w in zip(cases, keep))
        proc._tokenize_cached = from_file
        print("with the tokenizer of transformers 5:", res[g]["different_from_transformers_5"], "rows differ")
        i = 0
        for v in R.values():
            v["inputs"] = keep[i:i + len(v["texts"])]; i += len(v["texts"])
        json.dump(R, open(out, "w"), ensure_ascii=False)
        print("example", proc.tokenizer.convert_ids_to_tokens(keep[0][0]))
json.dump(res, open(out.replace(".json", "_check.json"), "w"), indent=1)
print("DONE")
