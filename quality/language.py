"""The Hebrew tests again in another language, with the same rows, categories and random choices. MASSIVE and Belebele have both.
  language.py files LANG BELEBELE_FILE DIR   writes choice_LANG.tsv (id, kind, category, text), passages_LANG.tsv, questions_LANG.tsv for language_choice.sql and language_search.sql
  language.py choice LANG [minilm|e5]        20 marked examples per category, the same rows, in Python
  language.py yesno LANG [minilm|e5]         the yes/no question about calendar and reminders: learn, 200 examples, active search, 5 seeds, 32-bit weights
LANG is a code of MASSIVE, such as ar-SA. Settings as in common.py. Limits fixed before the run with Arabic (2026-12-27): at most 5 points below
Hebrew in every test, and at least 80% for vai.classify."""
import sys, json, os, numpy as np, pandas as pd
from common import *
import common
mode, code = sys.argv[1], sys.argv[2]; short = code[:2]; ds = "massive_" + short; old = data("massive_he")
R = {json.loads(l)["id"]: json.loads(l) for l in open(f"{W}/data/massive/1.1/data/{code}.jsonl", encoding="utf-8")}
new = old.copy(); new["text"] = [R[i]["utt"].strip() for i in old.id]; assert (new.text != "").all() and all(R[i]["intent"] == l[0] for i, l in zip(old.id, old.labels))
common._c[ds] = new
clean = lambda s: " ".join(s.split())
if mode == "files":
    out = sys.argv[4]; sys.argv = ["classify_choice.py", "none"]
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "classify_choice.py"), encoding="utf-8").read().split("m = sys.argv[1]")[0]; exec(src)
    SETS[ds] = SETS["massive_he"]; d, lab, T, P, rng = rows(ds); K = list(SETS[ds])
    L = np.concatenate([rng.choice(P[lab[P] == k], min(20, (lab[P] == k).sum()), replace=False) for k in K])
    with open(f"{out}/choice_{short}.tsv", "w", encoding="utf-8") as f:
        for kind, I in (("mark", L), ("test", T)): f.writelines(f"{i}\t{kind}\t{SETS[ds][lab[i]]}\t{clean(d.text.values[i])}\n" for i in I)
    B = [json.loads(l) for l in open(os.environ["BELEBELE"], encoding="utf-8")]; ps = sorted({r["flores_passage"] for r in B}); ix = {p: i for i, p in enumerate(ps)}
    B = [B[i] for i in np.random.default_rng(3).permutation(len(B))[:150]]
    open(f"{out}/passages_{short}.tsv", "w", encoding="utf-8").writelines(f"{i}\t{clean(p)}\n" for i, p in enumerate(ps))
    open(f"{out}/questions_{short}.tsv", "w", encoding="utf-8").writelines(f"{i}\t{ix[r['flores_passage']]}\t{clean(r['question'])}\n" for i, r in enumerate(B))
    print("marks", len(L), "test", len(T), "passages", len(ps), "questions", len(B))
else:
    import learn
    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression
    import torch; torch.set_num_threads(int(os.environ.get("THREADS", "8")))
    name = (sys.argv + ["minilm"])[3]; pre = "query: " if name == "e5" else ""
    S = SentenceTransformer(f"{M}/{EMB[name]}", device="cpu", model_kwargs={"dtype": torch.float32}); S.max_seq_length = 128  # these texts are short
    vectors = lambda t: S.encode([pre + x for x in t], batch_size=64, normalize_embeddings=True)
    if mode == "choice":     # 20 marked examples per category, the rows of classify_choice.py
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "classify_choice.py"), encoding="utf-8").read().split("m = sys.argv[1]")[0]; exec(src)
        SETS[ds] = SETS["massive_he"]; d, lab, T, P, rng = rows(ds)
        L = np.concatenate([rng.choice(P[lab[P] == k], min(20, (lab[P] == k).sum()), replace=False) for k in SETS[ds]])
        c = LogisticRegression(C=10, class_weight="balanced", max_iter=1000).fit(vectors(d.text.values[L]), lab[L])
        print(name, code, "categories, percent right", round(100 * float((c.predict(vectors(d.text.values[T])) == lab[T]).mean()), 1))
        sys.exit()
    base = [q for q in Q if q["id"] == "H1_calendar_he"][0]; q = dict(base, id="H1_calendar_" + short, ds=ds)
    common._c[("q", name)] = {q["id"]: vectors([base["text"]])[0]}; common._c[(ds, name)] = vectors(new.text.tolist())
    F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "frozen.json"))); C, cw, th = F["learn"]["active"]
    r = [learn.job((q, name, "active", s, [(C, cw, th)], (200,)))[0] for s in range(5)]
    print(name, code, "yes/no, mean F1 on the 450 rows", round(100 * np.mean([x["sample"][2] for x in r]), 1), "on all test rows", round(100 * np.mean([x["full"][2] for x in r]), 1))
