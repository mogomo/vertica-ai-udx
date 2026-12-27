"""Speed and memory of the classification model. Token ids are made beforehand, so tokenizing is not in the speed.
Usage: bench_onnx.py speed INPUTS.json SECONDS PARALLEL OUT.jsonl MODEL.onnx...     one session, one thread per call, PARALLEL calls side by side
       bench_onnx.py memory INPUTS.json OUT.jsonl MODEL.onnx...                     two processes with the same file, 800 rows each"""
import json, os, subprocess, sys, threading, time
import numpy as np, onnxruntime as ort


def session(f):
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    return ort.InferenceSession(f, so, providers=["CPUExecutionProvider"])


def feeds(R, sets):
    return [{"input_ids": np.array([x[0]], np.int64), "label_positions": np.array(x[1], np.int64)} for d in sets for x in R[d]["inputs"]]


def smaps():
    m = {l.split()[0][:-1]: int(l.split()[1]) / 1024 for l in open("/proc/self/smaps_rollup").readlines()[1:]}
    return {"rss": m["Rss"], "private": m["Private_Clean"] + m["Private_Dirty"], "shared": m["Shared_Clean"] + m["Shared_Dirty"]}


mode = sys.argv[1]
R = json.load(open(sys.argv[2]))
if mode == "speed":
    secs, par, out = float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    for f in sys.argv[6:]:
        s = session(f)
        for ds in ("banking", "abcd"):
            F = feeds(R, [ds]); order = np.random.default_rng(1).permutation(len(F)); done = []; stop = [0.0]
            def work(k):
                while time.time() < stop[0]:
                    s.run(None, F[order[k % len(F)]]); done.append(time.time()); k += par
            for x in F[:par]: s.run(None, x) if x is F[0] else None
            t0 = time.time(); stop[0] = t0 + secs
            T = [threading.Thread(target=work, args=(k,)) for k in range(par)]
            [t.start() for t in T]; [t.join() for t in T]
            r = dict(model=f, set=ds, categories=len(R[ds]["labels"]), mean_tokens=round(float(np.mean([len(x[0]) for x in R[ds]["inputs"]])), 1), parallel=par,
                     texts=len(done), seconds=round(max(done) - t0, 2), texts_per_s=round(len(done) / (max(done) - t0), 1), load=os.getloadavg()[0], at=time.strftime("%F %T"))
            open(out, "a").write(json.dumps(r) + "\n"); print(r, flush=True)
elif mode == "memory":
    for f in sys.argv[4:]:
        p = [subprocess.Popen([sys.executable, __file__, "child", sys.argv[2], f], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for _ in range(2)]
        for x in p: assert x.stdout.readline().strip() == "ready"
        a = []
        for x in p:
            x.stdin.write("go\n"); x.stdin.flush(); a.append(json.loads(x.stdout.readline()))
        for x in p: x.stdin.close(); x.wait()
        r = dict(model=f, **a[0]); open(sys.argv[3], "a").write(json.dumps(r) + "\n"); print(r, flush=True)
else:
    F = sorted(feeds(R, list(R)), key=lambda x: x["input_ids"].size)[::-8]     # 100 rows, the longest one first
    base = smaps()
    s = session(sys.argv[3]); loaded = smaps()
    for x in F: s.run(None, x)
    print("ready", flush=True); sys.stdin.readline()
    end = smaps()
    print(json.dumps({"python_before_mb": round(base["rss"]), "after_loading_mb": {k: round(v) for k, v in loaded.items()}, "after_100_rows_mb": {k: round(v) for k, v in end.items()},
                      "longest_row_tokens": int(F[0]["input_ids"].size)}), flush=True)
    sys.stdin.read()
