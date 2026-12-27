"""Test A, step 5: GLiNER2 and GLiClass on CPU with their own Python packages (PyTorch, fp32). Tokenizing is inside these times.

Usage: gli_bench.py MODELS_DIR TOK_DIR LOCK OUT_JSONL [threads-config ...]
Each measurement takes the exclusive CPU lock by itself.
"""
import json, os, subprocess, sys, time

LABELS5 = ["billing", "delivery", "technical problem", "account access", "praise"]
ENT = ["person", "company", "product", "location", "date"]
CPUS = {"1thread_Pcore": ([1], 1), "6threads_6P": ([0, 1, 3, 6, 8, 10], 6), "14threads_14cores": ([0, 1, 3, 6, 8, 10, *range(12, 20)], 14)}


def child(models, tokd, lock, outp, name, conf):
    import torch
    from cpulock import Others, hold, settle
    cpus, nt = CPUS[conf]
    os.sched_setaffinity(0, cpus)
    torch.set_num_threads(nt)
    texts = {c: json.load(open(f"{tokd}/texts_{c}.json")) for c in ("short", "medium", "long")}
    with hold(lock, False):     # loading and one example use many threads: shared lock
        if name.startswith("gliner2"):
            from gliner2 import GLiNER2
            m = GLiNER2.from_pretrained(f"{models}/{name}")
            m.eval()
            tasks = {"classify5": lambda t, b: m.batch_classify_text(t, {"topic": LABELS5}, batch_size=b),
                     "extract5": lambda t, b: m.batch_extract_entities(t, ENT, batch_size=b)}
        else:
            from gliclass import GLiClassModel, ZeroShotClassificationPipeline
            from transformers import AutoTokenizer
            g = GLiClassModel.from_pretrained(f"{models}/{name}")
            tk = AutoTokenizer.from_pretrained(f"{models}/{name}", add_prefix_space=True)
            p = ZeroShotClassificationPipeline(g, tk, classification_type="single-label", device="cpu", progress_bar=False)
            tasks = {"classify5": lambda t, b: p(t, LABELS5, batch_size=b)}
        ex = "My internet from Bezeq has been down since Monday and Dana from support in Haifa did not call back."
        print("EXAMPLE", name, {k: str(f([ex], 1))[:300] for k, f in tasks.items()}, flush=True)
    for task, f in tasks.items():
        for cls in ("short",):
            s = sorted(texts[cls][:256], key=len)
            for b in (8,):
                for attempt in range(4):
                    with hold(lock, True), torch.inference_mode():
                        before = settle()
                        with Others() as o:
                            f(s[:b], b)
                            n = 200
                            v = []
                            for r in range(2):
                                x = sorted(texts[cls][r * n: (r + 1) * n], key=len)
                                t0 = time.time(); f(x, b); v.append(len(x) / (time.time() - t0))
                    clean = o.cores <= 0.6 and before <= 0.6
                    if clean:
                        break
                    print(f"  overlap before={before:.1f} others={o.cores:.1f}, discarded", flush=True)
                    time.sleep(5)
                if not clean:
                    print("NO CLEAN RUN", name, conf, task, cls, b, flush=True)
                    continue
                rss = [int(l.split()[1]) / 1024 for l in open("/proc/self/status") if l.startswith(("VmRSS", "VmHWM"))]
                r = dict(model=name, conf=conf, task=task, cls=cls, batch=b, n=n, texts_per_s=v, peak_mb=round(max(rss)), rss_mb=round(min(rss)), others_cores=round(o.cores, 2), at=time.strftime("%H:%M:%S"))
                open(outp, "a").write(json.dumps(r) + "\n")
                print(json.dumps(r), flush=True)


if sys.argv[1] == "child":
    child(*sys.argv[2:8])
else:
    models, tokd, lock, outp = map(os.path.abspath, sys.argv[1:5])
    for conf in sys.argv[5:] or ("14threads_14cores",):
        for name in ("gliner2-multi-v1", "gliclass-x-base"):
            r = subprocess.run([sys.executable, __file__, "child", models, tokd, lock, outp, name, conf])
            if r.returncode:
                print("FAILED", name, conf, flush=True)
    print("DONE", flush=True)
