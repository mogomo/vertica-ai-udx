#!/usr/bin/env bash
# Tests of vai.embed and vai.embed_rows, after make deploy.
#
#   tests/sql/embed.sh [MODEL [REFERENCE.txt.gz]]     default: e5-small, tests/data/reference_MODEL.txt.gz
. "$(dirname "$0")/lib.sh"
MODEL="${1:-e5-small}"
REFERENCE="${2:-tests/data/reference_$MODEL.txt.gz}"
P="USING PARAMETERS model = '$MODEL'"
[ -r "$REFERENCE" ] || { echo "embed.sh: $REFERENCE not found" >&2; exit 2; }

DIM="$(q "SELECT ARRAY_LENGTH(vai.embed('x' $P))")"
vsql -X -q -v ON_ERROR_STOP=1 >/dev/null <<S || exit 1
CREATE SCHEMA vai_test;
CREATE TABLE vai_test.ref (id INT, body LONG VARCHAR(100000), vec ARRAY[FLOAT, $DIM]) SEGMENTED BY HASH(id) ALL NODES;
-- NULL 'none': an empty field is an empty text
COPY vai_test.ref FROM LOCAL '$REFERENCE' GZIP DELIMITER E'\001' RECORD TERMINATOR E'\002' NO ESCAPE NULL 'none' ABORT ON ERROR DIRECT;
CREATE TABLE vai_test.bulk AS SELECT vai.embed_rows(id, body $P) OVER (PARTITION BEST) FROM vai_test.ref;
S

echo "== $MODEL, $DIM dimensions"
# The texts include bad UTF-8, an empty text and texts over 64,000 bytes. 8-bit models give slightly different
# vectors for some texts on another type of processor; tests/engine/test_engine.cpp explains the limits.
R="$(q "SELECT COUNT(*) || ' texts, ' || SUM((VECTOR_L2(r.vec, b.vec) < 0.0001)::INT) || ' as the reference, lowest cosine '
        || MIN(COSINE_SIMILARITY(r.vec, b.vec))::NUMERIC(9,6) || CASE WHEN COUNT(*) >= 200 AND MIN(COSINE_SIMILARITY(r.vec, b.vec)) > 0.99
        AND AVG((VECTOR_L2(r.vec, b.vec) < 0.0001)::INT) >= 0.5 THEN ' yes' ELSE ' no' END
        FROM vai_test.ref r JOIN vai_test.bulk b USING (id)")"
result "${R##* }" "embed_rows: ${R% *}"
is "embed gives the same vectors as embed_rows" "200|200" \
   "SELECT COUNT(*), SUM((VECTOR_L2(vai.embed(r.body $P), b.vec) < 0.00001)::INT) FROM vai_test.ref r JOIN vai_test.bulk b USING (id)"

is "NULL gives NULL, an empty text gives a vector" "t|f" "SELECT vai.embed(NULL::VARCHAR $P) IS NULL, vai.embed('' $P) IS NULL"
is "embed_rows keeps rows with a NULL text or id" "1|f;2|t;|f;" \
   "SELECT LISTAGG(COALESCE(id::VARCHAR, '') || '|' || CASE WHEN vec IS NULL THEN 't' ELSE 'f' END || ';' USING PARAMETERS separator = '')
    FROM (SELECT id, vec FROM (SELECT vai.embed_rows(id, t $P) OVER (PARTITION BEST) FROM
    (SELECT 1 AS id, 'a'::VARCHAR AS t UNION ALL SELECT 2, NULL UNION ALL SELECT NULL, 'c') x) y ORDER BY COALESCE(id, 9)) z"
is "max_tokens cuts the text" "t|f" "SELECT vai.embed('one two three four' $P, max_tokens = 3) = vai.embed('one five six' $P, max_tokens = 3),
    vai.embed('one two three four' $P) = vai.embed('one five six' $P)"

# The id comes back unchanged, whatever its type.
vsql -X -q -v ON_ERROR_STOP=1 <<S || exit 1
CREATE TABLE vai_test.ids AS SELECT id AS i, ('key ' || id)::VARCHAR(20) AS v, UUID_GENERATE() AS u, (id / 7)::NUMERIC(40, 10) AS n, (id / 7)::FLOAT AS f,
  DATE '2026-01-01' + id AS d, TIMESTAMPTZ '2026-01-01' + id * INTERVAL '1 hour' AS t, id % 2 = 0 AS b, id::CHAR(5) AS c, id::VARCHAR::VARBINARY(9) AS x FROM vai_test.ref;
S
for type in i:INT v:VARCHAR u:UUID n:NUMERIC f:FLOAT d:DATE t:TIMESTAMPTZ b:BOOLEAN c:CHAR x:VARBINARY; do
    c="${type%%:*}"
    is "id of type ${type#*:}" "0" "SELECT MAX(ABS(n)) FROM (SELECT id, SUM(s) AS n FROM
        (SELECT $c AS id, 1 AS s FROM vai_test.ids UNION ALL SELECT id, -1 FROM (SELECT vai.embed_rows($c, v $P) OVER (PARTITION BEST) FROM vai_test.ids) e) a
        GROUP BY id) g"
done

vsql -X -q -v ON_ERROR_STOP=1 >/dev/null <<S || exit 1
CREATE TABLE vai_test.auto (id INT, body VARCHAR(1000), vec ARRAY[FLOAT, $DIM] DEFAULT vai.embed(body $P));
INSERT INTO vai_test.auto (id, body) SELECT id, body::VARCHAR(1000) FROM vai_test.ref WHERE id < 100;
INSERT INTO vai_test.auto (id, body) VALUES (1000, 'x');
COPY vai_test.auto (id, body) FROM STDIN DELIMITER '|' ABORT ON ERROR;
1001|The printer does not work after the update.
\.
S
is "a DEFAULT column embeds new rows (INSERT, COPY)" "102|101" "SELECT COUNT(a.vec), SUM((VECTOR_L2(a.vec, b.vec) < 0.00001)::INT) FROM vai_test.auto a
    LEFT JOIN vai_test.bulk b ON b.id = CASE WHEN a.id = 1001 THEN 0 ELSE a.id END"

has "unknown model" "is not installed. Installed: " "SELECT vai.embed('x' USING PARAMETERS model = 'nope')"
has "max_tokens too large" "max_tokens must be from 1 to" "SELECT vai.embed('x' $P, max_tokens = 999999)"
has "embed_rows with one argument" "two arguments are needed" "SELECT vai.embed_rows(1 $P) OVER ()"
has "embed_rows with a number as text" "must be a text" "SELECT vai.embed_rows(1, 2 $P) OVER ()"
has "embed_rows with an array as id" "simple type" "SELECT vai.embed_rows(ARRAY[1], 'x'::VARCHAR $P) OVER ()"

cancel "a canceled embed_rows" "SELECT COUNT(vec) FROM (SELECT vai.embed_rows(a.id, a.body $P) OVER (PARTITION BEST) FROM vai_test.ref a
    CROSS JOIN vai_test.ref b CROSS JOIN (SELECT id FROM vai_test.ref WHERE id < 20) c) x"
is "a query after the cancel" "$DIM" "SELECT ARRAY_LENGTH(vai.embed('x' $P))"

finish embed
