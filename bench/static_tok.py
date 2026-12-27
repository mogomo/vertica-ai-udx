"""Test A: static models (C++ on token ids, and the Python package end to end) and the time of tokenizing alone.

Usage: static_tok.py MODELS_DIR TOK_DIR BUILD_DIR LOCK OUT_JSONL
The tokenizer here is the Hugging Face `tokenizers` package (Rust), called from Python. It is not our C++ tokenizer.
"""
import json, os, sys, time

models, tokd, build, lock, outp = map(os.path.abspath, sys.argv[1:6])
CONF = {"1thread_Pcore": ([1], 1), "6threads_6P": ([0, 1, 3, 6, 8, 10], 6), "22threads_all22": (list(range(22)), 22)}

if len(sys.argv) > 6:      # child: kind model class conf
    kind, name, cls, conf = sys.argv[6:10]
    cpus, n = CONF[conf]
    os.environ["RAYON_NUM_THREADS"] = str(n)
    os.environ["TOKENIZERS_PARALLELISM"] = "true" if n > 1 else "false"
    os.sched_setaffinity(0, cpus)
    texts = json.load(open(f"{tokd}/texts_{cls}.json"))
    if kind == "tokenize":
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(f"{models}/{name}/tokenizer.json")
        t.no_padding(); t.enable_truncation(512)
        f = lambda: t.encode_batch(texts)
    else:
        from model2vec import StaticModel
        m = StaticModel.from_pretrained(f"{models}/{name}")
        f = lambda: m.encode(texts, use_multiprocessing=False)
    f()
    t0, k = time.time(), 0
    while time.time() - t0 < 4:
        f(); k += len(texts)
    print(json.dumps({"texts_per_s": k / (time.time() - t0)}))
    sys.exit()

from cpulock import Turn, exclusive_run
done = {json.loads(l)["key"] for l in open(outp)} if os.path.exists(outp) else set()
jobs = []
m = "potion-multilingual-128M"
for rep in range(2):
    for conf, (cpus, n) in CONF.items():
        if n == 6:
            continue
        jobs.append((f"static_v3|{m}|short|{conf}|{rep}", [f"{build}/static_bench_v3", "--model", f"{models}/{m}/model.safetensors", "--tokens",
                     f"{tokd}/{m}.short.bin", "--cpus", ",".join(map(str, cpus)), "--callers", n, "--secs", 2, "--warm", 0.5]))
        jobs.append((f"python_e2e|{m}|short|{conf}|{rep}", [sys.executable, __file__, *sys.argv[1:6], "e2e", m, "short", conf]))
        jobs.append((f"tokenize|{m}|short|{conf}|{rep}", [sys.executable, __file__, *sys.argv[1:6], "tokenize", m, "short", conf]))
turn = Turn(lock)
for key, cmd in jobs:
    if key in done:
        continue
    p, others, before, disc, clean = exclusive_run(turn, cmd)
    if p.returncode or not clean:
        print("FAILED" if p.returncode else "NO CLEAN RUN", key, p.stderr[-300:], flush=True)
        continue
    r = json.loads(p.stdout.strip().splitlines()[-1])
    kind, m, cls, conf, rep = key.split("|")
    r.update(key=key, kind=kind, model=m, cls=cls, conf=conf, rep=int(rep), others_cores=round(others, 2))
    open(outp, "a").write(json.dumps(r) + "\n")
    print(key, round(r["texts_per_s"]), flush=True)
print("DONE", flush=True)
