# Time of 20 and 100 rows with different OVER clauses, and of a whole search. After ndcg.sh, with an exclusive CPU lock.
export PATH=$PATH:/opt/vertica/bin
one() { # name, partition, rows, query numbers
 { echo '\o /dev/null'; echo '\timing on'
   for q in $4; do echo "SELECT vai.rerank(pid, question, passage) OVER ($2) FROM (SELECT pid, question, passage, r FROM vai_rr.c WHERE lang='eng_Latn' AND qid BETWEEN $q AND $(( q + $3 / 20 - 1))) x;"; done; } > t.sql
 echo "$1, $3 rows: $(vsql -X -f t.sql | sed -n 's/.*formatted: \([0-9.]*\) ms/\1/p' | awk '{printf "%.0f ms  ", $1}')"; }
for n in 8 16 32 64; do one "MOD(HASH(id), $n)" "PARTITION BY MOD(HASH(pid), $n)" 20 "1 2 3"; done
one "id" "PARTITION BY pid" 20 "1 2 3"
one "row number" "PARTITION BY r" 20 "1 2 3"
one "BEST" "PARTITION BEST" 20 "1 2"
for n in 16 32; do one "MOD(HASH(id), $n)" "PARTITION BY MOD(HASH(pid), $n)" 100 "1 11 21"; done
one "id" "PARTITION BY pid" 100 "1 11 21"
cat > s.sql <<'S'
\timing on
WITH q AS (SELECT vai.embed('What is the largest river in the world?') AS v),
best AS (SELECT pid AS id, passage FROM vai_rr.pv CROSS JOIN q WHERE lang = 'eng_Latn' ORDER BY COSINE_SIMILARITY(pv.v, q.v) DESC LIMIT 20)
SELECT id, score::NUMERIC(4,3) FROM (SELECT vai.rerank(id, 'What is the largest river in the world?'::VARCHAR, passage) OVER (PARTITION BY MOD(HASH(id), 32)) FROM best) r ORDER BY score DESC LIMIT 3;
S
sed -i 2,3p s.sql 2>/dev/null; cat > s2.sql <<'S'
\timing on
\i one.sql
\i one.sql
\i one.sql
S
sed -n '/^WITH/,$p' s.sql | awk '!seen[$0]++' > one.sql; vsql -X -f s2.sql | grep -v "^$"
