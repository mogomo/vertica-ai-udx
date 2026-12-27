# Raw results of the UDx tests

`all_functions.txt` is the output of examples/all_functions.sql with the default model `e5-small`. The other files were measured with the first default model, `minilm`.

Explained in [docs/VERTICA_NOTES.md](../../docs/VERTICA_NOTES.md). Paths are shortened.

- The files in this folder and in `eon/`: measured on 2026-12-27 with a test library, not with the product.
- `library.txt` (embed), `learn.txt` (learn, predict, matches, suggest), `learn_categories.txt` (learn with several categories, category), `classify.txt` and `rerank.txt`: measured with the product.
- `scripts/`: what made the results. They expect the author's folder layout. `scripts/learn/`: for `learn.txt` and `learn_categories.txt`. `scripts/classify_speed.sh`: for `classify.txt`. `scripts/rerank/`: for `rerank.txt`. `scripts/spike/`: the test library, with the probe functions and a
  first version of `learn`. Known defect there: after a failed model load, an empty entry stays in the table of models.
