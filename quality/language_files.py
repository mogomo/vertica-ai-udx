"""Files of all category sets for language_choice.sql: language_files.py DIR. banking, abcd, en, he: the rows of classify_choice.py; ar: those of he in Arabic."""
import sys, os, json, numpy as np
import common; from common import *
out = sys.argv[1]; sys.argv = ["classify_choice.py", "none"]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "classify_choice.py"), encoding="utf-8").read().split("m = sys.argv[1]")[0])
R = {json.loads(l)["id"]: json.loads(l)["utt"].strip() for l in open(f"{W}/data/massive/1.1/data/ar-SA.jsonl", encoding="utf-8")}
common._c["massive_ar"] = data("massive_he").assign(text=[R[i] for i in data("massive_he").id]); SETS["massive_ar"] = SETS["massive_he"]
for ds in SETS:
    d, lab, T, P, rng = rows(ds); K = list(SETS[ds]); L = np.concatenate([rng.choice(P[lab[P] == k], min(20, (lab[P] == k).sum()), replace=False) for k in K])
    with open(f"{out}/choice_{ds[-2:] if ds.startswith('massive') else ds}.tsv", "w", encoding="utf-8") as f:
        for kind, I in (("mark", L), ("test", T)): f.writelines(f"{i}\t{kind}\t{SETS[ds][lab[i]]}\t{' '.join(d.text.values[i].split()).replace(chr(92), '/')}\n" for i in I)
    print(ds, len(L), "marks", len(T), "test rows")
