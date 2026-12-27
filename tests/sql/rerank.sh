#!/usr/bin/env bash
# Tests of vai.rerank, after make deploy_rerank.
#
#   tests/sql/rerank.sh [REFERENCE.txt.gz]     default: tests/data/reference_rerank.txt.gz
. "$(dirname "$0")/lib.sh"
REFERENCE="${1:-tests/data/reference_rerank.txt.gz}"
[ -r "$REFERENCE" ] || { echo "rerank.sh: $REFERENCE not found" >&2; exit 2; }

vsql -X -q -v ON_ERROR_STOP=1 >/dev/null <<S || exit 1
CREATE SCHEMA vai_test;
CREATE TABLE vai_test.ref (id INT, query VARCHAR(1000), passage VARCHAR(10000), score FLOAT) SEGMENTED BY HASH(id) ALL NODES;
COPY vai_test.ref (id, query, passage, score, ids FILLER VARCHAR(10000), output FILLER VARCHAR(100)) FROM LOCAL '$REFERENCE' GZIP DELIMITER E'\001' RECORD TERMINATOR E'\002' NO ESCAPE ABORT ON ERROR DIRECT;
S
S="OVER (PARTITION BY MOD(HASH(id), 16))"
R="$(q "SELECT n || ' pairs, largest difference of a score ' || largest::NUMERIC(9,7) || CASE WHEN same = n AND largest < 0.001 THEN ' yes' ELSE ' no' END
        FROM (SELECT COUNT(*) AS n, COUNT(o.score) AS same, MAX(ABS(o.score - r.score)) AS largest
        FROM vai_test.ref r LEFT JOIN (SELECT vai.rerank(id, query, passage) $S FROM vai_test.ref) o USING (id)) x")"
result "${R##* }" "rerank: ${R% *}"

is "NULL and blank texts give NULL, an id may be NULL" "1|f;2|t;3|t;4|t;5|t;|f;" \
   "SELECT LISTAGG(COALESCE(id::VARCHAR, '') || '|' || (score IS NULL)::CHAR || ';' USING PARAMETERS separator = '')
    FROM (SELECT * FROM (SELECT vai.rerank(id, a, b) OVER (PARTITION BEST) FROM (SELECT 1 AS id, 'a'::VARCHAR AS a, 'b'::VARCHAR AS b UNION ALL SELECT 2, NULL, 'b'
    UNION ALL SELECT 3, 'a', NULL UNION ALL SELECT 4, '', 'b' UNION ALL SELECT 5, 'a', E' \t\n' UNION ALL SELECT NULL, 'a', 'b') x) y ORDER BY COALESCE(id, 9)) z"
is "the id can be a VARCHAR, the texts LONG VARCHAR" "key 1|t" \
   "SELECT id, score BETWEEN 0 AND 1 FROM (SELECT vai.rerank('key 1'::VARCHAR, 'Where is my parcel?'::LONG VARCHAR, 'It arrives today.'::LONG VARCHAR) OVER ()) x"
is "a long passage is cut" "t" "SELECT ABS(MAX(score) - MIN(score)) < 0.000001 FROM (SELECT vai.rerank(id, 'Where is my parcel?'::VARCHAR, p USING PARAMETERS max_tokens = 64) OVER ()
    FROM (SELECT 1 AS id, REPEAT('Your parcel arrives today. ', 100)::VARCHAR(65000) AS p UNION ALL SELECT 2, REPEAT('Your parcel arrives today. ', 2000)::VARCHAR(65000)) x) y"
if [ "$(q "SELECT COUNT(*) FROM user_libraries WHERE schema_name = 'vai' AND lib_name = 'vai_lib'")" != 0 ]; then   # the main library is not needed
    is "a search: the best 5 by COSINE_SIMILARITY, then by rerank" "3" "
        WITH q AS (SELECT 'My machine does not print'::VARCHAR AS query),
             best AS (SELECT id, q.query, passage FROM vai_test.ref CROSS JOIN q WHERE id < 10   -- the first query has all passages
                      ORDER BY COSINE_SIMILARITY(vai.embed(passage), vai.embed(q.query)) DESC LIMIT 5)
        SELECT id FROM (SELECT vai.rerank(id, query, passage) $S FROM best) r ORDER BY score DESC LIMIT 1"
fi

has "max_tokens too large" "max_tokens must be from 1 to 1024" "SELECT vai.rerank(1, 'a'::VARCHAR, 'b'::VARCHAR USING PARAMETERS max_tokens = 1025) OVER ()"
has "a query that is too long" "the query is too long: it needs" "SELECT vai.rerank(1, REPEAT('word ', 600)::VARCHAR(3000), 'b'::VARCHAR) OVER ()"
has "a missing passage" "three arguments are needed" "SELECT vai.rerank(1, 'a'::VARCHAR) OVER ()"
has "a number as query" "the second argument must be a text" "SELECT vai.rerank(1, 2, 'b'::VARCHAR) OVER ()"
has "a number as passage" "the third argument must be a text" "SELECT vai.rerank(1, 'a'::VARCHAR, 2) OVER ()"

cancel "a canceled rerank" "SELECT COUNT(score) FROM (SELECT vai.rerank(a.id, a.query, b.passage) OVER (PARTITION BEST) FROM vai_test.ref a CROSS JOIN vai_test.ref b) x"
is "a query after the cancel" "t" "SELECT score > 0 FROM (SELECT vai.rerank(1, 'Where is my parcel?'::VARCHAR, 'It arrives today.'::VARCHAR) OVER ()) x"
finish rerank
