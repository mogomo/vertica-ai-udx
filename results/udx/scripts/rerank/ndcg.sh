# nDCG@10 in SQL, and scores against Python. In a folder of its own: REPO, PYTHON and BELEBELE_DIR must be set. Drop the schema vai_rr afterwards.
cat > data.py <<'P'
import json, os, numpy as np
with open("p.txt","w") as fp, open("q.txt","w") as fq:
    for lang in ("eng_Latn","heb_Hebr"):
        R=[json.loads(l) for l in open(f"{os.environ['BELEBELE_DIR']}/belebele_{lang}.jsonl",encoding="utf-8")]
        P=sorted({r["flores_passage"] for r in R}); ix={p:i for i,p in enumerate(P)}
        R=[R[i] for i in np.random.default_rng(3).permutation(len(R))[:150]]
        for i,p in enumerate(P): fp.write(f"{lang}\x01{i}\x01{p}\x02")
        for i,r in enumerate(R): fq.write(f"{lang}\x01{i}\x01{r['question']}\x01{ix[r['flores_passage']]}\x02")
P
"$PYTHON" data.py
cat > n.sql <<'P'
\set ON_ERROR_STOP on
\timing on
CREATE SCHEMA vai_rr;
CREATE TABLE vai_rr.p (lang VARCHAR(10), pid INT, passage VARCHAR(8000)); CREATE TABLE vai_rr.q (lang VARCHAR(10), qid INT, question VARCHAR(2000), gold INT);
COPY vai_rr.p FROM LOCAL 'p.txt' DELIMITER E'\001' RECORD TERMINATOR E'\002' NO ESCAPE ABORT ON ERROR;
COPY vai_rr.q FROM LOCAL 'q.txt' DELIMITER E'\001' RECORD TERMINATOR E'\002' NO ESCAPE ABORT ON ERROR;
CREATE TABLE vai_rr.pv AS SELECT *, vai.embed(passage) AS v FROM vai_rr.p;
CREATE TABLE vai_rr.qv AS SELECT *, vai.embed(question) AS v FROM vai_rr.q;
CREATE TABLE vai_rr.c AS SELECT * FROM (SELECT q.lang, qid, pid, question, passage, pid = gold AS good, ROW_NUMBER() OVER (PARTITION BY q.lang, qid ORDER BY COSINE_SIMILARITY(p.v, q.v) DESC) AS r
  FROM vai_rr.qv q JOIN vai_rr.pv p ON q.lang = p.lang) x WHERE r <= 20;
CREATE TABLE vai_rr.s AS SELECT vai.rerank(id, question, passage) OVER (PARTITION BY MOD(HASH(id), 16)) FROM (SELECT lang || '|' || qid || '|' || pid AS id, question, passage FROM vai_rr.c) x;
SELECT lang, COUNT(DISTINCT qid) AS questions, COUNT(*) AS pairs, (100 * SUM(CASE WHEN good AND r <= 10 THEN 1/LOG(2, r + 1) ELSE 0 END) / 150)::NUMERIC(5,1) AS before,
  (100 * SUM(CASE WHEN good AND n <= 10 THEN 1/LOG(2, n + 1) ELSE 0 END) / 150)::NUMERIC(5,1) AS after
FROM (SELECT c.*, ROW_NUMBER() OVER (PARTITION BY lang, qid ORDER BY score DESC) AS n FROM vai_rr.c JOIN vai_rr.s ON s.id = c.lang || '|' || qid || '|' || pid) x GROUP BY lang ORDER BY lang;
P
vsql -X -f n.sql
vsql -X -A -t -F $'\001' -R $'\002' -c "SELECT question, passage, score FROM vai_rr.c JOIN vai_rr.s ON s.id = c.lang || '|' || qid || '|' || pid WHERE MOD(HASH(s.id), 15) = 0" -o pairs.txt
"$PYTHON" - <<'P'
import json
r=[x.split("\x01") for x in open("pairs.txt",encoding="utf-8",newline="").read().split("\x02") if x.strip()]
json.dump([[a,b] for a,b,_ in r],open("pairs.json","w")); json.dump([float(c) for *_,c in r],open("sql.json","w")); print(len(r),"pairs out")
P
D="$REPO"
"$PYTHON" $D/tests/data/make_rerank_reference.py $D/third_party/download/rerank.original.onnx $D/third_party/download/rerank.tokenizer.json big.txt.gz pairs.json
gunzip -kf big.txt.gz
$D/build/test_rerank $D/third_party/onnxruntime/lib/libonnxruntime.so.1 $D/third_party/rerank big.txt 9 | head -5
"$PYTHON" - <<'P'
import json
ref=[float(x.split("\x01")[3]) for x in open("big.txt",encoding="utf-8",newline="").read().split("\x02") if x]
s=json.load(open("sql.json")); print("SQL against Python:",len(s),"pairs, largest difference",max(abs(a-b) for a,b in zip(s,ref)))
P
echo DONE
