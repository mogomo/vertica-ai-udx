"""Writes the test rows of quality/classify_choice.py to rows.json, unchanged. Usage: dump_rows.py QUALITY_SRC_DIR OUT.json"""
import json, sys
src, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, src)
code = open(f"{src}/classify_choice.py").read()
ns = {}
exec(code[:code.index("m = sys.argv[1]")], ns)      # names, sets and the row choice only
res = {}
for ds, names in ns["SETS"].items():
    d, lab, T, P, rng = ns["rows"](ds)
    keys = list(names)
    res[ds] = {"labels": [names[k] for k in keys], "gold": [keys.index(lab[i]) for i in T], "texts": [d.text.values[i] for i in T]}
json.dump(res, open(out, "w"), ensure_ascii=False)
print({k: (len(v["texts"]), len(v["labels"])) for k, v in res.items()})
