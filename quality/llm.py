"""LLM yardstick through a local llama-server. llm.py <part> [options]; restartable: rows already in the output file are skipped.
parts: pilot | dev | main | negation | fewshot. Output: out/llm_<part>.jsonl"""
import sys, json, time, urllib.request, numpy as np, os
from common import *; from llmsample import sample
U = os.environ.get("LLM_URL", "http://127.0.0.1:8091")
SYS = "You read customer messages and answer one question about each message. Answer only yes or no."
HINT = " Answer yes only if this is the main reason for the message."
GR = 'root ::= "yes" | "no" | "Yes" | "No"'
def post(p, b):
    return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=500))
_t = None
def wrap(user):
    """chat template of the model, reasoning off"""
    global _t
    if _t is None:
        _t = post("/apply-template", {"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": "@@@"}],
                                      "chat_template_kwargs": {"enable_thinking": False}, "add_generation_prompt": True})["prompt"].split("@@@")
        print(repr(_t), flush=True)
    return _t[0] + user + _t[1]
def ask(question, text, hint="", shots=()):
    s = "".join(f"\n\nMessage:\n{t}\n\nAnswer: {a}" for t, a in shots)
    pr = wrap(f"Question: {question}{hint}{s}\n\nMessage:\n{text}\n\nAnswer:")
    r = post("/completion", dict(prompt=pr, n_predict=1, temperature=0, grammar=GR, n_probs=20, cache_prompt=True, id_slot=0))
    top = r["completion_probabilities"][0]; c = {"yes": 0.0, "no": 0.0}
    for z in top.get("top_logprobs", top.get("top_probs", [])):
        k = z["token"].strip().lower()
        if k in c: c[k] += float(np.exp(z["logprob"])) if "logprob" in z else z["prob"]
    tm = r["timings"]; tot = c["yes"] + c["no"]
    return r["content"].strip().lower(), (c["yes"] / tot if tot else None), tm["prompt_n"], tm["prompt_ms"] + tm["predicted_ms"]
def shots(q):
    d = data(q["ds"]); y = labels(q); P = ~d.test.values; rng = np.random.default_rng(0); r = []
    for v, a in ((1, "yes"), (0, "no")): r += [(d.text[int(i)][:1000], a) for i in rng.choice(np.where(P & (y == v))[0], 4, replace=False)]
    return [r[i] for i in rng.permutation(8)]
def main():
    part = sys.argv[1]; fn = f"{W}/out/llm_{part}.jsonl"; done = set()
    if os.path.exists(fn): done = {(x["q"], x["v"], x["row"]) for x in map(json.loads, open(fn))}
    todo = []; F = json.load(open("frozen.json")) if os.path.exists("frozen.json") else {}
    if part == "pilot":
        for qi, n in (("D1_credit", 10), ("D3_subscription", 20), ("D4_student_loan", 20)):
            q = [x for x in Q if x["id"] == qi][0]; i = np.random.default_rng(1).choice(np.where(data(q["ds"]).test.values)[0], n, replace=False); todo.append((q, "plain", "", i, ()))
    if part == "dev": todo = [(q, v, h, sample(q, True)[0], ()) for q in Q if q["kind"] == "dev" for v, h in (("plain", ""), ("main", HINT))]
    H = HINT if F.get("llm_prompt") == "main" else ""
    if part == "main": todo = [(q, F["llm_prompt"], H, sample(q)[0], ()) for k in ("ordinary", "rare", "hebrew") for q in Q if q["kind"] == k]
    if part == "fewshot": todo = [(q, "shots", H, sample(q)[0], shots(q)) for q in Q if q["kind"] == "ordinary"]
    if part == "negation":
        q = dict(id="N_problem", ds="negation", text="Does the customer say that there is a problem now?")
        todo = [(q, "plain", "", np.arange(len(data("negation"))), ())]
    total = sum(len(x[3]) for x in todo); f = open(fn, "a"); n = 0; t0 = time.time()
    print(f"progress {part} {len(done)}/{total} {time.strftime('%H:%M:%S')}", flush=True)
    for q, v, h, idx, sh in todo:
        T = data(q["ds"]).text
        for i in map(int, idx):
            if (q["id"], v, i) in done: continue
            a, p, pn, ms = ask(q["text"], T[i], h, sh); n += 1
            f.write(json.dumps(dict(q=q["id"], v=v, row=i, a=a, p=p, tokens=pn, ms=round(ms, 1))) + "\n"); f.flush(); pause_point()
        print(q["id"], v, "rows so far", n, "sec", round(time.time() - t0, 1), flush=True)
    print("DONE", part, flush=True)
main()
