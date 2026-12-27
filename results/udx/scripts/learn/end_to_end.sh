#!/usr/bin/env bash
# learn from 200 marked rows, in SQL only. Usage: end_to_end.sh banking.csv SEED ...
# banking.csv: id, y (1, 0, or -1 for rows that are left out), test (true or false), text; fields end with 0x01, rows with 0x02.
# The column y answers for the person who marks the rows.
set -euo pipefail
QUESTION="Does the customer say that money is still pending, or that a transfer, top-up or deposit has not arrived yet?"
v() { vsql -X -q -A -t -v ON_ERROR_STOP=1; }
v <<S
CREATE SCHEMA vai_e2e;
CREATE TABLE vai_e2e.raw (id INT, y INT, test BOOLEAN, body VARCHAR(2000)) SEGMENTED BY HASH(id) ALL NODES;
COPY vai_e2e.raw FROM LOCAL '$1' DELIMITER E'\001' RECORD TERMINATOR E'\002' NO ESCAPE ABORT ON ERROR DIRECT;
CREATE TABLE vai_e2e.t AS SELECT r.id, r.y = 1 AS truth, r.test, e.vec FROM vai_e2e.raw r JOIN
  (SELECT vai.embed_rows(id, body) OVER (PARTITION BEST) FROM vai_e2e.raw) e USING (id) WHERE r.y >= 0;
CREATE TABLE vai_e2e.marks (seed INT, round INT, id INT, reason VARCHAR(10), label BOOLEAN);
CREATE TABLE vai_e2e.rules (seed INT, examples INT, positives INT, cv_f1 FLOAT, rule VARCHAR(65000));
S
shift
for seed in "$@"; do
    # First round: 10 most similar to the question, 10 random.
    v <<S
INSERT INTO vai_e2e.marks SELECT $seed, 0, s.id, s.reason, t.truth FROM (SELECT vai.suggest(id, sim USING PARAMETERS n = 20, first = TRUE, seed = $seed) OVER ()
  FROM (SELECT id, COSINE_SIMILARITY(vec, vai.embed('$QUESTION')) AS sim FROM vai_e2e.t WHERE NOT test) x) s JOIN vai_e2e.t USING (id);
COMMIT;
S
    # 18 rounds of 10: learn from the marks, score the rest of the pool, suggest.
    for round in $(seq 1 18); do echo "
INSERT INTO vai_e2e.marks SELECT $seed, $round, s.id, s.reason, t.truth FROM (SELECT vai.suggest(id, p USING PARAMETERS seed = $seed) OVER () FROM
  (SELECT id, vai.predict(vec, rule) AS p FROM vai_e2e.t CROSS JOIN (SELECT vai.learn(vec, label) OVER () FROM vai_e2e.marks JOIN vai_e2e.t USING (id) WHERE seed = $seed) r
   WHERE NOT test AND id NOT IN (SELECT id FROM vai_e2e.marks WHERE seed = $seed)) x) s JOIN vai_e2e.t USING (id);
COMMIT;"; done | v >/dev/null
    v <<S
INSERT INTO vai_e2e.rules SELECT $seed, examples, positives, cv_f1, rule FROM (SELECT vai.learn(vec, label USING PARAMETERS model = 'minilm') OVER ()
  FROM vai_e2e.marks JOIN vai_e2e.t USING (id) WHERE seed = $seed) x;
COMMIT;
S
done
v <<S
SELECT 'seed ' || seed || ': ' || examples || ' examples, ' || positives || ' positive, cv_f1 ' || cv_f1::NUMERIC(5,3) || '; test half: precision ' || (tp / found)::NUMERIC(5,3)
    || ', recall ' || (tp / truths)::NUMERIC(5,3) || ', F1 ' || (2 * tp / (found + truths))::NUMERIC(5,4) || ' on ' || n || ' rows'
  FROM (SELECT seed, examples, positives, cv_f1, SUM((m AND truth)::INT) AS tp, SUM(m::INT) AS found, SUM(truth::INT) AS truths, COUNT(*) AS n
        FROM (SELECT r.seed, examples, positives, cv_f1, truth, vai.matches(vec, rule) AS m FROM vai_e2e.t CROSS JOIN vai_e2e.rules r WHERE test) x GROUP BY 1, 2, 3, 4) y ORDER BY 1;
S
