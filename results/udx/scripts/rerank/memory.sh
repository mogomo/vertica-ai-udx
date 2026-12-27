# Memory of the fenced process: its own, not shared (RssAnon). After ndcg.sh.
export PATH=$PATH:/opt/vertica/bin
run() { # over, rows, tokens
 vsql -X -A -t -c "SELECT COUNT(score) FROM (SELECT vai.rerank(id, 'Where is my parcel?'::VARCHAR, p USING PARAMETERS max_tokens = $3) OVER ($1) FROM (SELECT pid AS id, REPEAT(LEFT(passage,300)::VARCHAR(300), 30)::VARCHAR(9000) AS p FROM vai_rr.p ORDER BY pid LIMIT $2) x) y; SELECT SLEEP(1);" >/dev/null & v=$!
 m=0; last=0; th=0
 while kill -0 $v 2>/dev/null; do
  for p in $(pgrep -f 'vertica-udx-C\+\+'); do a=$(awk '/RssAnon/{print int($2/1024)}' /proc/$p/status 2>/dev/null); [ -n "$a" ] && [ "$a" -gt 100 ] && { last=$a; [ $a -gt $m ] && m=$a; }; done
  sleep 0.05
 done; echo "OVER ($1) rows $2 max_tokens $3: peak $m MB, one second after the end $last MB of its own"; }
run "" 3 512; run "" 3 1024; run "PARTITION BY MOD(HASH(id), 16)" 48 512; run "PARTITION BY MOD(HASH(id), 16)" 48 1024
vsql -X -A -t -c "PROFILE SELECT vai.rerank(pid, question, passage) OVER (PARTITION BY MOD(HASH(pid), 16)) FROM vai_rr.c WHERE qid=1" 2>&1 >/dev/null | grep -i -E "require|hint"
