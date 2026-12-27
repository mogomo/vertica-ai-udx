"""prep_concepts.py <folder with concept files>: one table of the example texts, for embed.py"""
import sys, glob, json, pandas as pd
from common import W
T = sorted({x["text"] for f in glob.glob(sys.argv[1] + "/*.jsonl") for x in map(json.loads, open(f, encoding="utf-8")) if x["type"] == "example"})
d = pd.DataFrame(dict(id=range(len(T)), text=T)); d["labels"] = [["concept"]] * len(d); d["test"] = False; d.to_parquet(f"{W}/data/concepts.parquet"); print(len(d), "different texts")
D = [json.loads(open(f, encoding="utf-8").readline()) for f in sorted(glob.glob(sys.argv[1] + "/*.jsonl"))]
d = pd.DataFrame(dict(id=[x["concept"] for x in D], text=[x["definition"] for x in D])); d["labels"] = [["definition"]] * len(d); d["test"] = False; d.to_parquet(f"{W}/data/definitions.parquet"); print(len(d), "definitions")
