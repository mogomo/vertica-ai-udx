"""Test A: tables (median, min-max) from the raw files. Usage: summarize.py RESULTS_DIR"""
import collections, json, os, statistics as st, sys
d = sys.argv[1]


def rows(f):
    p = os.path.join(d, f)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def fmt(v):
    m = st.median(v)
    k = (lambda x: f"{x:,.0f}") if m >= 20 else (lambda x: f"{x:.2f}")
    return f"{k(m)} ({k(min(v))}-{k(max(v))}, n={len(v)})"


def table(rs, row, col, val="texts_per_s", title=""):
    g, cs, rk = collections.defaultdict(list), [], []
    for r in rs:
        a, c = row(r), col(r)
        g[a, c].append(r[val])
        if c not in cs: cs.append(c)
        if a not in rk: rk.append(a)
    if not g: return
    cs = sorted(cs, key=lambda c: (["short", "medium", "long"].index(c) if c in ("short", "medium", "long") else 0, c))
    print(f"\n### {title}\n\n| | " + " | ".join(map(str, cs)) + " |\n|" + "---|" * (len(cs) + 1))
    for a in sorted(rk):
        print(f"| {' / '.join(map(str, a))} | " + " | ".join(fmt(g[a, c]) if g[a, c] else "" for c in cs) + " |")


b = rows("speed_batch.jsonl")
table(b, lambda r: (r["conf"], r["prec"], f"batch {r['batch']:>2}"), lambda r: r["cls"], title="Batch size, MiniLM, texts per second")
m = rows("speed_final.jsonl")
table(m, lambda r: (r["model"], r["prec"], r["conf"], f"batch {r['batch']}"), lambda r: r["cls"], title="Final runs, texts (or pairs) per second")
table(m, lambda r: (r["model"], r["prec"], r["conf"], f"batch {r['batch']}"), lambda r: r["cls"], "tokens_per_s", "Final runs, tokens per second")
s = rows("speed_final.jsonl")
s = [r for r in s if len(r["steps"]) > 8]
if s:
    print("\n### Sustained runs, 65 s\n\n| run | whole run | first 10 s | last 30 s | MHz first / last | max C |\n|---|---|---|---|---|---|")
    g = collections.defaultdict(list)
    for r in s: g[(r["model"], r["prec"], r["cls"], r["conf"])].append(r)
    for k, v in g.items():
        f = [st.mean(x[1] for x in r["steps"][:2]) for r in v]; l = [st.mean(x[1] for x in r["steps"][-6:]) for r in v]
        print("|", " / ".join(k), "|", fmt([r["texts_per_s"] for r in v]), "|", fmt(f), "|", fmt(l), "|", f"{st.median(r['steps'][0][2] for r in v):.0f} / {st.median(r['steps'][-1][2] for r in v):.0f}", "|", max(r["temp_max"] for r in v), "|")
t = rows("static_tok.jsonl")
table(t, lambda r: (r["kind"], r["model"], r["conf"]), lambda r: r["cls"], title="Static models and tokenizing alone, texts per second")
g = [dict(r, texts_per_s=x) for r in rows("gli.jsonl") for x in r["texts_per_s"]]
table(g, lambda r: (r["model"], r["task"], r["conf"], f"batch {r['batch']}"), lambda r: r["cls"], title="GLiNER2 and GLiClass, texts per second")
mem = rows("memory.jsonl")
if mem:
    print("\n### Memory, MiniLM, MB\n\n| form | processes | RSS each | private each | shared each | total (PSS) |\n|---|---|---|---|---|---|")
    g = collections.OrderedDict()
    for r in mem: g.setdefault((r["tag"], r["procs"]), []).append(r)
    for k, v in g.items():
        q = lambda x: f"{st.median(r[x] for r in v):.0f}"
        print("|", k[0], "|", k[1], "|", " | ".join(q(x) for x in ("rss_mb_per_proc", "private_mb_per_proc", "shared_mb_per_proc", "pss_mb_total")), "|")
