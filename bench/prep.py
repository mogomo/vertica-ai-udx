"""Test A, step 1: public texts -> length classes -> token id files for the C++ programs.

Usage: prep.py DATA_DIR MODELS_DIR OUT_DIR
Token file format: int32 n, int32 len[n], int32 ids[sum].
"""
import gzip, json, os, random, sys, time
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

data, models, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)

XLMR = "paraphrase-multilingual-MiniLM-L12-v2"
# name: (query prefix, document prefix)
EMB = {XLMR: ("", ""), "multilingual-e5-small": ("query: ", "passage: "), "granite-embedding-97m-multilingual-r2": ("", "")}
RERANK = ["mmarco-mMiniLMv2-L12-H384-v1", "multilingual-reranker-small"]
STATIC = ["potion-multilingual-128M", "potion-base-8M"]
CLASSES = {"short": (16, 32), "medium": (96, 160), "long": (256, 512)}
N = 2048


def tok(name, maxlen=512):
    t = Tokenizer.from_file(f"{models}/{name}/tokenizer.json")
    t.no_padding()
    t.enable_truncation(maxlen)
    return t


def write(path, ids):
    with open(path, "wb") as f:
        np.array([len(ids)], "<i4").tofile(f)
        np.array([len(x) for x in ids], "<i4").tofile(f)
        np.concatenate([np.array(x, "<i4") for x in ids]).tofile(f)


def static_ids(t, texts):
    """Model2Vec rules: no special tokens, drop the unknown token, at most 512 tokens."""
    unk = json.loads(t.to_str())["model"].get("unk_token")
    if unk is None:
        u = json.loads(t.to_str())["model"].get("unk_id")
    else:
        u = t.token_to_id(unk)
    r = []
    for e in t.encode_batch(texts, add_special_tokens=False):
        r.append([i for i in e.ids if i != u][:512])
    return r


def col(path, *names):
    d = pq.read_table(path).to_pydict()
    return [d[n] for n in names]


info = {}
tx = tok(XLMR, 100000)
random.seed(7)
pools = {}
for lang, corpus in (("eng", "eng-corpus-0.parquet"), ("heb", "heb-corpus.parquet")):
    ans = col(f"{data}/{corpus}", "text")[0]
    ans = [a.strip() for a in ans if a and a.strip()]
    ans = list(dict.fromkeys(ans))
    qs = [q.strip() for q in col(f"{data}/{lang}-queries.parquet", "text")[0]]
    random.shuffle(ans)
    if lang == "eng":
        ans = ans[:60000]
    pool = list(dict.fromkeys(qs + ans))
    ln = [len(e.ids) for e in tx.encode_batch([p[:20000] for p in pool])]
    info[f"{lang}_natural_token_percentiles_10_25_50_75_90_99"] = [int(x) for x in np.percentile(ln, [10, 25, 50, 75, 90, 99])]
    for c, (lo, hi) in CLASSES.items():
        s = [p for p, l in zip(pool, ln) if lo <= l <= hi]
        random.shuffle(s)
        pools[lang, c] = s
        info[f"{lang}_{c}_available"] = len(s)

classes = {}
for c in CLASSES:
    s = pools["eng", c][: N // 2] + pools["heb", c][: N // 2]
    random.shuffle(s)
    classes[c] = s
    json.dump(s, open(f"{out}/texts_{c}.json", "w"), ensure_ascii=False)

# rerank pairs: a real question with a passage of the length class (relevance does not matter for speed)
qs = {l: col(f"{data}/{l}-queries.parquet", "text")[0] for l in ("eng", "heb")}
pairs = {c: [(random.choice(qs[random.choice(("eng", "heb"))]), t) for t in s] for c, s in classes.items()}

json.dump(pairs["medium"], open(f"{out}/pairs_medium.json", "w"), ensure_ascii=False)
def stats(ids):
    l = np.array([len(x) for x in ids])
    return dict(n=len(l), mean=round(float(l.mean()), 1), median=int(np.median(l)), min=int(l.min()), max=int(l.max()))

counts = {}
for m in list(EMB) + RERANK + STATIC:
    t = tok(m, 512) if m not in STATIC else tok(m, 100000)
    if m in STATIC:
        t.no_truncation()
    for c, s in classes.items():
        if m in EMB:
            ids = [e.ids for e in t.encode_batch([EMB[m][1] + x for x in s])]
        elif m in RERANK:
            ids = [e.ids for e in t.encode_batch(pairs[c])]
        else:
            ids = static_ids(t, s)
        write(f"{out}/{m}.{c}.bin", ids)
        counts.setdefault(m, {})[c] = stats(ids)
info["token_counts"] = counts

# quality sets -------------------------------------------------------------
Q = {}
sts = [json.loads(l) for l in gzip.open(f"{data}/stsb-test.jsonl.gz", "rt")]
Q["stsb_a"], Q["stsb_b"] = [r["sentence1"] for r in sts], [r["sentence2"] for r in sts]
gold = {"stsb": [r["score"] for r in sts]}
for lang, f in (("eng", "eng_Latn"), ("heb", "heb_Hebr")):
    rows = [json.loads(l) for l in open(f"{data}/belebele_{f}.jsonl")]
    links = list(dict.fromkeys(r["link"] + r["flores_passage"] for r in rows))
    pos = {k: i for i, k in enumerate(links)}
    psg = [None] * len(links)
    for r in rows:
        psg[pos[r["link"] + r["flores_passage"]]] = r["flores_passage"]
    Q[f"bele_{lang}_q"], Q[f"bele_{lang}_d"] = [r["question"] for r in rows], psg
    gold[f"bele_{lang}"] = [[pos[r["link"] + r["flores_passage"]]] for r in rows]
# WebFAQ Hebrew: every query, 10,000 answers (all relevant ones plus random others)
cid, ctext = col(f"{data}/heb-corpus.parquet", "id", "text")
qid, qtext = col(f"{data}/heb-queries.parquet", "id", "text")
rq, rc, rs = col(f"{data}/heb-qrels.parquet", "query-id", "corpus-id", "score")
need = {c for c, s in zip(rc, rs) if s > 0}
others = [i for i, c in enumerate(cid) if c not in need]
random.shuffle(others)
keep = sorted([i for i, c in enumerate(cid) if c in need] + others[: max(0, 10000 - len(need))])
cid, ctext = [cid[i] for i in keep], [ctext[i] for i in keep]
cp, rel = {c: i for i, c in enumerate(cid)}, {}
for q, c, s in zip(rq, rc, rs):
    if s > 0:
        rel.setdefault(q, []).append(cp[c])
Q["webfaq_heb_q"], Q["webfaq_heb_d"] = [t for q, t in zip(qid, qtext) if q in rel], ctext
gold["webfaq_heb"] = [rel[q] for q in qid if q in rel]
json.dump(gold, open(f"{out}/gold.json", "w"))
json.dump(Q, open(f"{out}/quality_texts.json", "w"), ensure_ascii=False)
info["quality_sizes"] = {k: len(v) for k, v in Q.items()}
for m in list(EMB) + STATIC:
    # the MiniLM model is shipped with a limit of 128 tokens; the quality test keeps it
    t = tok(m, 128 if m == XLMR else 512) if m in EMB else tok(m, 100000)
    if m in STATIC:
        t.no_truncation()
    for k, s in Q.items():
        if m in EMB:
            # E5 card: "query: " on both sides for symmetric tasks, query/passage for retrieval
            p = EMB[m][0] if (k.endswith("_q") or k.startswith("stsb")) else EMB[m][1]
            ids = [e.ids for e in t.encode_batch([p + x for x in s])]
        else:
            ids = static_ids(t, s)
        write(f"{out}/{m}.{k}.bin", ids)
json.dump(info, open(f"{out}/info.json", "w"), indent=1)
print(json.dumps(info, indent=1))
