"""classify as it would be used: choose one of several named categories, without examples. classify_choice.py gliner2|gliclass|embed
Fixed before the run: the category names below (first wording, not tuned), 200 test rows per set, one run.
Rule: classify is good enough for version 1 if a model puts at least 80% of the rows, on average over the sets, into the right category.
embed: `names` = the category name most similar to the text (MiniLM), `learn20` = one rule trained on 20 marked examples per category."""
import sys, json, time, os, numpy as np
from common import *
SETS = {
 "banking": {"card_arrival": "new card has not arrived", "lost_or_stolen_card": "lost or stolen card", "exchange_rate": "exchange rate", "request_refund": "customer wants a refund",
   "terminate_account": "close the account", "change_pin": "change the PIN", "declined_card_payment": "card payment was declined", "transaction_charged_twice": "charged twice",
   "age_limit": "minimum age for an account", "verify_my_identity": "identity check"},
 "abcd": {"recover_username": "forgotten user name", "recover_password": "forgotten password", "reset_2fa": "lost two-factor code", "credit_card": "credit card not accepted",
   "search_results": "website search does not work", "shopping_cart": "shopping cart does not work", "slow_speed": "website is slow", "missing": "package is missing",
   "cost": "question about the shipping cost", "return_size": "return because of the wrong size"},
 "massive_en": {k: v for k, v in dict(alarm="alarm clock", calendar="calendar", weather="weather", email="email", cooking="cooking", transport="travel and transport", news="news", lists="lists").items()}}
SETS["massive_he"] = SETS["massive_en"]
def rows(ds):
    d = data(ds); lab = np.array([l[0] for l in d["labels"]]); L = SETS[ds]
    if ds.startswith("massive"): lab = np.array([x.split("_")[0] for x in lab])
    ok = np.isin(lab, list(L)); rng = np.random.default_rng(1); T = np.where(ok & d.test.values)[0]
    return d, lab, rng.choice(T, min(200, len(T)), replace=False), np.where(ok & ~d.test.values)[0], rng
m = sys.argv[1]; out = []
if m == "gliclass":
    from gliclass import GLiClassModel, ZeroShotClassificationPipeline
    from transformers import AutoTokenizer
    p = f"{M}/gliclass-x-base"; pipe = ZeroShotClassificationPipeline(GLiClassModel.from_pretrained(p), AutoTokenizer.from_pretrained(p), classification_type="single-label", device="cpu", progress_bar=False)
    best = lambda T, N: [z[0]["label"] for z in pipe(T, N, batch_size=8)]
elif m == "gliner2":
    from gliner2 import AutoExtractor
    model = AutoExtractor.from_pretrained(f"{M}/gliner2-multi-v1", map_location="cpu"); model.eval()
    def best(T, N):
        r = model.batch_classify_text(T, {"answer": {"labels": N, "multi_label": True, "cls_threshold": 0.0}}, batch_size=8, include_confidence=True)
        return [max(z["answer"], key=lambda x: x["confidence"])["label"] for z in r]
for ds in SETS:
    d, lab, T, P, rng = rows(ds); names = SETS[ds]; back = {v: k for k, v in names.items()}; t0 = time.time()
    if m != "embed":
        import torch; torch.set_num_threads(12)
        with torch.inference_mode(): g = [back[x] for x in best([d.text.values[i] for i in T], list(back))]
        R = {m: g}
    else:
        from sentence_transformers import SentenceTransformer
        from sklearn.linear_model import LogisticRegression
        S = SentenceTransformer([p for p in (f"{M}/paraphrase-multilingual-MiniLM-L12-v2",) if os.path.exists(p)][0], device="cpu"); X = emb(ds, "minilm"); K = list(names)
        V = S.encode([names[k] for k in K], normalize_embeddings=True); L = np.concatenate([rng.choice(P[lab[P] == k], min(20, (lab[P] == k).sum()), replace=False) for k in K])
        R = {"names": [K[i] for i in np.argmax(X[T] @ V.T, 1)], "learn20": list(LogisticRegression(C=10, class_weight="balanced", max_iter=1000).fit(X[L], lab[L]).predict(X[T]))}
    for k, g in R.items(): out.append(dict(set=ds, method=k, categories=len(names), rows=len(T), accuracy=round(100 * float(np.mean(np.array(g) == lab[T])), 1), ms=round(1000 * (time.time() - t0) / len(T), 1))); print(json.dumps(out[-1]), flush=True)
open(f"{W}/out/choice_{m}.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in out)); print("DONE", m)
