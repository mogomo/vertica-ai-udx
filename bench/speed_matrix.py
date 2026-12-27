"""Test A, step 4: the speed runs. Runs are made under the exclusive CPU lock, in pieces of about 3 minutes, so other jobs get their turn.

Usage: speed_matrix.py PLAN MODELS_DIR VARIANTS_DIR TOK_DIR BUILD_DIR LOCK OUT_JSONL
Runs already in OUT_JSONL are skipped, so a stopped plan can be started again.
"""
import json, os, random, sys, time
from cpulock import Turn, exclusive_run

plan, models, variants, tokd, build, lock, outp = sys.argv[1], *map(os.path.abspath, sys.argv[2:8])
MINI, E5, GR = "paraphrase-multilingual-MiniLM-L12-v2", "multilingual-e5-small", "granite-embedding-97m-multilingual-r2"
RR = ("mmarco-mMiniLMv2-L12-H384-v1", "multilingual-reranker-small")
P, ALL = "0,1,3,6,8,10", "0-21"       # one thread on each of the 6 P-cores; all 22 hardware threads
CORES = "0,1,3,6,8,10,12-19"          # one thread per core, without the two low-power cores
CONF = {
    "1thread_Pcore": ["--cpus", "1", "--procs", 1, "--intra", 1],
    "1session_6P": ["--cpus", P, "--procs", 1, "--intra", 6],
    "6procs_6P": ["--cpus", P, "--procs", 6, "--intra", 1, "--pin", 1],
    "1session_14cores": ["--cpus", CORES, "--procs", 1, "--intra", 14],
    "14procs_14cores": ["--cpus", CORES, "--procs", 14, "--intra", 1, "--pin", 1],
    "1session_all22": ["--cpus", ALL, "--procs", 1, "--intra", 22],
    "22procs_all22": ["--cpus", ALL, "--procs", 22, "--intra", 1, "--pin", 1],
    "1shared_session_22callers": ["--cpus", ALL, "--procs", 1, "--callers", 22, "--intra", 1],
}
PAD = {GR: 179935, RR[1]: 0}


def mfile(m, prec):
    return f"{models}/{m}/onnx/model.onnx" if prec == "fp32" else f"{variants}/{m}.{prec}.onnx"


def job(m, prec, cls, conf, batch, secs, rep, extra=()):
    pool = "none" if m in RR else "cls" if m == GR else "mean"
    return dict(key=f"{plan}|{m}|{prec}|{cls}|{conf}|b{batch}|r{rep}", model=m, prec=prec, cls=cls, conf=conf, rep=rep, secs=secs,
                cmd=[f"{build}/ort_bench", "--model", mfile(m, prec), "--tokens", f"{tokd}/{m}.{cls}.bin", "--pool", pool, "--pad", PAD.get(m, 1),
                     "--batch", batch, "--secs", secs, *CONF[conf], *extra])


jobs = []
if plan == "batch":
    for rep in range(3):
        for prec in ("fp32", "int8"):
            for cls in ("short", "medium", "long"):
                for b in {"short": (1, 4, 8, 16, 32, 64), "medium": (1, 4, 8, 16, 32), "long": (1, 2, 4, 8)}[cls]:
                    jobs.append(job(MINI, prec, cls, "1thread_Pcore", b, 3, rep))
                for b in {"short": (8, 32), "medium": (4, 16), "long": (1, 4)}[cls]:
                    jobs.append(job(MINI, prec, cls, "14procs_14cores", b, 4, rep))
elif plan == "final":
    # The runs that decide the design. Two repeats; a third one is added by hand when they differ by more than 5%.
    for rep in range(2):
        for prec in ("int8", "fp32"):
            jobs.append(job(MINI, prec, "short", "22procs_all22", 16, 65, rep, ("--step", 5)))
        jobs.append(job(MINI, "int8", "short", "22procs_all22", 1, 8, rep))   # batch 1: int8 vectors then do not depend on the neighbours
        jobs.append(job(MINI, "int8", "short", "14procs_14cores", 16, 8, rep))
        jobs.append(job(MINI, "int8", "short", "1session_all22", 16, 8, rep))
        jobs.append(job(MINI, "int8", "medium", "22procs_all22", 8, 8, rep))
        jobs.append(job(MINI, "int8", "long", "22procs_all22", 1, 8, rep))
        jobs.append(job(GR, "int8", "short", "22procs_all22", 16, 8, rep))
        jobs.append(job(GR, "fp32", "short", "22procs_all22", 16, 8, rep))
        jobs.append(job(RR[1], "int8", "medium", "22procs_all22", 8, 8, rep))
        jobs.append(job(RR[1], "fp32", "medium", "22procs_all22", 8, 8, rep))
if plan == "batch":
    # random order inside each repeat, so that heat from one kind of run does not always hit the same next run
    reps = sorted({j["rep"] for j in jobs})
    out = []
    for r in reps:
        x = [j for j in jobs if j["rep"] == r]
        random.Random(r).shuffle(x)
        out += x
    jobs = out

done = set()
if os.path.exists(outp):
    done = {json.loads(l)["key"] for l in open(outp)}
todo = [j for j in jobs if j["key"] not in done and j["rep"] < int(os.environ.get("REPS", 3))]
print(f"{len(todo)} runs to do of {len(jobs)}, measuring time {sum(j['secs'] + 1 for j in todo) / 60:.0f} min plus loading", flush=True)
turn = Turn(lock)
for i, j in enumerate(todo):
    t = time.time()
    p, others, before, discarded, clean = exclusive_run(turn, j["cmd"])
    if p.returncode:
        print("FAILED RUN", j["key"], p.stderr[-300:], flush=True)
        continue
    if not clean:
        print("NO CLEAN RUN", j["key"], f"others={others:.1f}", flush=True)
        continue
    r = json.loads(p.stdout)
    r.update({k: j[k] for k in ("key", "model", "prec", "cls", "conf", "rep")})
    r.update(others_cores=round(others, 2), busy_before=round(before, 2), discarded=discarded)
    r["at"] = time.strftime("%H:%M:%S")
    with open(outp, "a") as f:
        f.write(json.dumps(r) + "\n")
    print(f"{i + 1}/{len(todo)} {j['key']} {r['texts_per_s']:.1f}/s {r['mhz_avg']:.0f}MHz {r['temp_max']:.0f}C others={others:.2f} took={time.time() - t:.0f}s", flush=True)
print("DONE", flush=True)
