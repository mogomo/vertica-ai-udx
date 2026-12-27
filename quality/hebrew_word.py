import json,sys; sys.path.insert(0,".")
from common import *; from llmsample import sample
q=[x for x in Q if x["id"]=="H1_calendar_he"][0]; i,w=sample(q); y=labels(q)[i]; he=data("massive_he")
m=np.array(["התראה" in he.text[int(r)] or "התראות" in he.text[int(r)] for r in i]); out={"rows_with_word":int(m.sum())}
L={}
for r in map(json.loads,open(W+"/out/llm_main.jsonl")): L.setdefault(r["q"],{})[r["row"]]=r["a"]=="yes"
def both(n,H): out[n]={k:[round(float(np.mean([wprf(y[s],h[s],w[s])[j] for h in H])),3) for j in range(3)] for k,s in (("all",m|True),("without_word",~m))}
both("llm_he",[np.array([L["H1_calendar_he"][int(r)] for r in i])]); both("llm_en",[np.array([L["H1_calendar_en"][int(r)] for r in i])])
for mo in ("minilm","potion"):
    for l in ("he","en"): both(f"{mo}_{l}",[np.array([c=="1" for c in r["hits"]]) for r in map(json.loads,open(W+f"/out/learn_{mo}.jsonl")) if r["q"]=="H1_calendar_"+l and r["strat"]=="active"])
json.dump(out,open(W+"/res/hebrew_word.json","w"),indent=1); print(json.dumps(out))
