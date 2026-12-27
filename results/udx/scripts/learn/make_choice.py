"""choice.csv for categories.sh: the rows of quality/classify_choice.py, method learn20. Also cat_x.npy and cat_y.npy (Banking77, 10 categories,
int8 vectors) for tests/data/make_learn_reference.py. Run it in the folder above quality/, with VAI_Q as for the scripts there."""
import sys; sys.path.insert(0,'quality')
import numpy as np
from common import *
src=open('quality/classify_choice.py').read(); exec(src[src.index("SETS = {"):src.index("m = sys.argv[1]")])
d=data("banking"); lab=np.array([l[0] for l in d["labels"]]); K=sorted(SETS["banking"]); ok=np.isin(lab,K)
np.save("cat_x.npy",emb("banking","minilm8")[ok]); np.save("cat_y.npy",np.array([K.index(x) for x in lab[ok]]))
f=open("choice.csv","wb"); n=0
for ds in SETS:
    d,lab,T,P,rng=rows(ds)
    L=np.concatenate([rng.choice(P[lab[P]==k],min(20,(lab[P]==k).sum()),replace=False) for k in SETS[ds]])
    for part,R in (("false",L),("true",T)):
        for i in R: f.write(f"{n}\x01{ds}\x01{part}\x01{SETS[ds][lab[i]]}\x01{d.text.values[i]}\x02".encode()); n+=1
    print(ds,len(L),"to learn from,",len(T),"to test")
