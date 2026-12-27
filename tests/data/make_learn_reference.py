"""Examples with the probabilities of scikit-learn, to test src/engine/learner.

  pip install scikit-learn==1.10.0 numpy
  python3 make_learn_reference.py yes_no reference_learn.txt                      # small random sets, in the repository
  python3 make_learn_reference.py categories reference_learn_categories.txt
  python3 make_learn_reference.py yes_no out.txt vectors.npy labels.npy ROWS      # real vectors; labels 0 or 1; ROWS to train on
  python3 make_learn_reference.py categories out.txt vectors.npy labels.npy ROWS  # labels 0, 1, 2 ...; ROWS per category

One row per line: use (1 = train on it, 0 = only score it), label, probability, vector.
With categories the first line has their number, and a row has one probability per category.
"""
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

several, out = sys.argv[1] == "categories", sys.argv[2]
rng = np.random.default_rng(1)
if len(sys.argv) == 3 and several:
    # four categories of different size
    y = np.repeat([0, 1, 2, 3], [40, 25, 15, 10])
    x = rng.normal(size=(90, 6)) * 3
    x[np.arange(90), y] += 3
    use = rng.permutation(90) < 60
elif len(sys.argv) == 3:
    x = rng.normal(size=(90, 8)) * 5
    y = (x[:, 0] - x[:, 1] + rng.normal(size=90) * 5 > 4).astype(int)
    use = np.arange(90) < 60
else:
    x, y, rows = np.load(sys.argv[3]).astype(float), np.load(sys.argv[4]), int(sys.argv[5])
    order = rng.permutation(len(y))
    if several:
        train = np.concatenate([order[y[order] == k][:rows] for k in range(y.max() + 1)])
    else:  # a third positive
        yes, no = order[y[order] == 1], order[y[order] == 0]
        train = np.r_[yes[: rows // 3], no[: rows - rows // 3]]
    other = np.setdiff1d(order, train)
    other = rng.permutation(other)[:500] if several else other[:500]
    x, y, use = x[np.r_[train, other]], y[np.r_[train, other]], np.arange(len(train) + len(other)) < len(train)
unit = x / np.linalg.norm(x, axis=1, keepdims=True)
# as in src/engine/learner.h; alpha = 1 / C
spread = max(((unit[use] - unit[use].mean(0)) ** 2).sum(1).mean(), 0.05)
model = LogisticRegression(alpha=spread / 7.5, class_weight="balanced", solver="newton-cholesky", tol=1e-12, max_iter=1000).fit(unit[use], y[use])
p = model.predict_proba(unit)
p = p if several else p[:, 1:]
with open(out, "w") as f:
    if several:
        f.write(f"{p.shape[1]}\n")
    for u, label, q, v in zip(use, y, p, x):
        f.write(f"{int(u)} {label} " + " ".join("%.12g" % e for e in q) + " " + " ".join("%.9g" % e for e in v) + "\n")
print(len(y), "rows,", int(use.sum()), "to train on; examples per class", np.bincount(y[use]).tolist())
