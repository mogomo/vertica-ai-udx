"""The first 10,000 CFPB rows (they are in random order) as an own data set, so that the slower model has less to embed."""
import numpy as np
from common import W, data, emb
N = 10000; data("cfpb").iloc[:N].to_parquet(f"{W}/data/cfpb10k.parquet"); np.save(f"{W}/data/emb_cfpb10k_minilm.npy", emb("cfpb", "minilm")[:N])
z = np.load(f"{W}/data/parts_cfpb.npz"); k = z["row"] < N; np.savez(f"{W}/data/parts_cfpb10k.npz", emb=z["emb"][k], row=z["row"][k])
c = np.bincount(z["row"]); print("parts per complaint: mean %.2f, median %d, 95%% %d, share with one part %.2f" % (c.mean(), np.median(c), np.percentile(c, 95), (c == 1).mean()))
