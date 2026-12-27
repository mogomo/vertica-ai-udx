#!/usr/bin/env bash
# Speed and memory of vai.classify. Usage: classify_speed.sh REFERENCE.txt.gz (made by tests/data/make_classify_reference.py from the 800 rows)
# Memory: RssAnon and mapped file pages of the process that runs the function, read every 0.1 s.
set -euo pipefail
v() { vsql -X -q -A -t -v ON_ERROR_STOP=1 "$@"; }
trap 'v -c "DROP SCHEMA IF EXISTS vai_cls CASCADE" 2>/dev/null' EXIT
v <<S
CREATE SCHEMA vai_cls;
CREATE TABLE vai_cls.ref (id INT, categories VARCHAR(1000), body VARCHAR(2000), answer VARCHAR(200)) SEGMENTED BY HASH(id) ALL NODES;
COPY vai_cls.ref (id, categories, body, answer, p FILLER FLOAT, ids FILLER LONG VARCHAR(100000), scores FILLER VARCHAR(1000)) FROM LOCAL '$1' GZIP DELIMITER E'\001'
  RECORD TERMINATOR E'\002' NO ESCAPE ABORT ON ERROR DIRECT;
CREATE TABLE vai_cls.long AS SELECT a.id, (REPEAT(a.body || ' ', 40))::VARCHAR(8000) AS body FROM vai_cls.ref a WHERE a.id < 48;
S
LIST="$(v -c "SELECT categories FROM vai_cls.ref WHERE id = 0")"
one="SELECT category FROM (SELECT vai.classify(1, 'x'::VARCHAR USING PARAMETERS categories = 'a|b') OVER ()) x;"
run() { # NAME SQL: in a new session, after one call that loads the model
    local out; out=$(mktemp)
    printf '%s\n\\timing\n%s\n\\timing\n' "$one" "$2" | v > "$out" 2>&1 & local sql=$!
    local most=0 file=0 pid a f
    while kill -0 $sql 2>/dev/null; do
        for pid in $(pgrep -f vertica-udx || true); do
            a=$(awk '/^RssAnon/ {print int($2 / 1024)}' /proc/$pid/status 2>/dev/null || echo 0); f=$(awk '/^RssFile/ {print int($2 / 1024)}' /proc/$pid/status 2>/dev/null || echo 0)
            [ "${a:-0}" -gt $most ] && { most=$a; file=$f; }
        done
        sleep 0.1
    done
    echo "== $1"; sed 1d "$out"; echo "memory of its own at most $most MB, mapped files then $file MB"; rm "$out"
}
uptime
where="FROM vai_cls.ref WHERE categories = '$LIST'"
over="OVER (PARTITION BY MOD(id, 16))"   # PARTITION BEST uses one instance for 200 rows
run "200 Banking texts, 10 categories" "SELECT COUNT(*) FROM (SELECT vai.classify(id, body USING PARAMETERS categories = '$LIST') $over $where) x;"
run "the same, max_tokens = 128" "SELECT COUNT(*) FROM (SELECT vai.classify(id, body USING PARAMETERS categories = '$LIST', max_tokens = 128) $over $where) x;"
run "48 texts of 512 tokens" "SELECT COUNT(*) FROM (SELECT vai.classify(id, body USING PARAMETERS categories = '$LIST') $over FROM vai_cls.long) x;"
uptime
