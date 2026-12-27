"""Zero-shot classify and extract. zeroshot.py <model> dev|main|negation|extract. Restartable per question.
Writes out/zs_<part>_<model>.jsonl (one line per row) and out/extract_<model>.jsonl (one line per data set)."""
import sys, time, json, re, os, torch, numpy as np, collections
from common import *; from llmsample import sample, subsample
torch.set_num_threads(int(os.environ.get("THREADS", "12")))
MODELS = {"gliner2": "gliner2-multi-v1", "gliner25": "gliner2.5-multi-v1", "gliclass": "gliclass-x-base"}
mk, part = sys.argv[1:3]; path = f"{M}/{MODELS[mk]}"
if not os.path.exists(path): path = f"{W}/models/{MODELS[mk]}"
if mk == "gliclass":
    from gliclass import GLiClassModel, ZeroShotClassificationPipeline
    from transformers import AutoTokenizer
    pipe = ZeroShotClassificationPipeline(GLiClassModel.from_pretrained(path), AutoTokenizer.from_pretrained(path), classification_type="multi-label", device="cpu", progress_bar=False)
    def scores(T, labs):
        r = pipe(T, labs, threshold=0.0, batch_size=8); return [{x["label"]: x["score"] for x in z}.get(labs[0], 0.0) for z in r]
else:
    from gliner2 import AutoExtractor
    model = AutoExtractor.from_pretrained(path, map_location="cpu"); model.eval()
    def scores(T, labs):
        r = model.batch_classify_text(T, {"answer": {"labels": labs, "multi_label": True, "cls_threshold": 0.0}}, batch_size=8, include_confidence=True)
        return [{x["label"]: float(x["confidence"]) for x in z["answer"]}.get(labs[0], 0.0) for z in r]
FMT = {"alone": lambda s: [s], "other": lambda s: [s, "something else"]}
def classify():
    fn = f"{W}/out/zs_{part}_{mk}.jsonl"; done = set()
    if os.path.exists(fn): done = {(x["q"], x["v"], x["row"]) for x in map(json.loads, open(fn))}
    if part == "dev": todo = [(q, v, sample(q, True)[0]) for q in Q if q["kind"] == "dev" for v in FMT]
    if part == "main": v = json.load(open("frozen.json"))["zeroshot"][mk]; todo = [(q, v, subsample(q)[0]) for q in Q if q["id"] in KEEP]
    if part == "negation": v = json.load(open("frozen.json"))["zeroshot"][mk]; todo = [(dict(id="N_problem", ds="negation", short="the customer has a problem now"), v, np.arange(len(data("negation"))))]
    for q, v, idx in todo:
        T = data(q["ds"]).text; o = sorted((int(i) for i in idx if (q["id"], v, int(i)) not in done), key=lambda i: len(T[i]))
        for b in range(0, len(o), 64):
            c = o[b:b + 64]; t0 = time.time()
            with torch.inference_mode(): s = scores([T[i] for i in c], FMT[v](q["short"]))
            dt = time.time() - t0
            with open(fn, "a") as f: f.write("".join(json.dumps(dict(q=q["id"], v=v, row=i, p=round(float(x), 5), ms=round(1000 * dt / len(c), 1))) + "\n" for i, x in zip(c, s)))
            pause_point()
        if o: print(mk, q["id"], v, len(o), flush=True)
TY = {"person": "person", "place": "place_name", "business": "business_name", "event": "event_name", "date": "date", "time": "time", "food": "food_type", "currency": "currency_name"}
def sets():
    for lang in ("en-US", "he-IL"):
        R = [json.loads(l) for l in open(f"{W}/data/massive/1.1/data/{lang}.jsonl", encoding="utf-8")]; inv = {v: k for k, v in TY.items()}; D = []
        for x in R:
            if x["partition"] != "test": continue
            t, g, p = "", [], 0; a = x["annot_utt"]
            for m in re.finditer(r"\[(\w+) : ([^\]]*)\]", a):
                t += a[p:m.start()]; s = len(t); t += m.group(2); p = m.end()
                if m.group(1) in inv: g.append((s, len(t), inv[m.group(1)]))
            D.append((t + a[p:], g))
        yield "massive_" + lang, [D[i] for i in np.random.default_rng(SEED).choice(len(D), 300, replace=False)], list(TY)
WORDS = dict(literarygenre="literary genre", magazine="magazine", musicgenre="music genre", musicalartist="musical artist", musicalinstrument="musical instrument",
             academicjournal="academic journal", astronomicalobject="astronomical object", chemicalcompound="chemical compound", chemicalelement="chemical element",
             politicalparty="political party", programlang="programming language", misc="other named thing")
def extract():
    fn = f"{W}/out/extract_{mk}.jsonl"; done = {json.loads(l)["set"] for l in open(fn)} if os.path.exists(fn) else set()
    for name, D, ty in sets():
        if name in done: continue
        nm = {t: WORDS.get(t) or re.sub(r"(?<=[a-z])(?=[A-Z])", " ", t).lower().replace("_", " ") for t in ty}; back = {v: k for k, v in nm.items()}; C = collections.Counter(); t0 = time.time()
        R = []; pf = f"{W}/out/extract_{mk}_{name}.part.jsonl"
        if os.path.exists(pf): R = [json.loads(l) for l in open(pf)]
        while len(R) < len(D):
            with torch.inference_mode(): z = model.batch_extract_entities([d[0] for d in D[len(R):len(R) + 64]], list(back), batch_size=8, threshold=0.5, include_spans=True, include_confidence=True)
            z = [{k: [[e["start"], e["end"], round(float(e["confidence"]), 4)] for e in v] for k, v in x["entities"].items()} for x in z]; R += z
            with open(pf, "a") as f: f.write("".join(json.dumps(x) + "\n" for x in z))
            pause_point()
        for (t, g), r in zip(D, R):
            p = {(e[0], e[1], back[k]) for k, v in r.items() for e in v}; g = set(g)
            for x in p & g: C["tp", x[2]] += 1
            for x in p - g: C["fp", x[2]] += 1
            for x in g - p: C["fn", x[2]] += 1
        def f(tp, fp, fn_): p = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn_) if tp + fn_ else 0; return [round(v, 4) for v in (p, r, 2 * p * r / (p + r) if p + r else 0)]
        S = lambda k: sum(v for (a, _), v in C.items() if a == k)
        o = dict(set=name, model=mk, rows=len(D), gold=S("tp") + S("fn"), micro=f(S("tp"), S("fp"), S("fn")), types={y: f(C["tp", y], C["fp", y], C["fn", y]) + [C["tp", y] + C["fn", y]] for y in ty})
        open(fn, "a").write(json.dumps(o) + "\n"); print(json.dumps(o), flush=True)
extract() if part == "extract" else classify()
print("DONE", mk, part, flush=True)
