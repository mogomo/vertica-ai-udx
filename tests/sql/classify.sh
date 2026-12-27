#!/usr/bin/env bash
# Tests of vai.classify, after make deploy_classify.
#
#   tests/sql/classify.sh [REFERENCE.txt.gz]     default: tests/data/reference_classify.txt.gz
. "$(dirname "$0")/lib.sh"
REFERENCE="${1:-tests/data/reference_classify.txt.gz}"
[ -r "$REFERENCE" ] || { echo "classify.sh: $REFERENCE not found" >&2; exit 2; }
C="USING PARAMETERS categories = 'refund|delivery problem'"

vsql -X -q -v ON_ERROR_STOP=1 >/dev/null <<S || exit 1
CREATE SCHEMA vai_test;
CREATE TABLE vai_test.ref (id INT, categories VARCHAR(1000), body VARCHAR(2000), answer VARCHAR(200), probability FLOAT)
    SEGMENTED BY HASH(id) ALL NODES;
COPY vai_test.ref (id, categories, body, answer, probability, ids FILLER LONG VARCHAR(100000), scores FILLER VARCHAR(1000)) FROM LOCAL '$REFERENCE' GZIP DELIMITER E'\001' RECORD TERMINATOR E'\002' NO ESCAPE ABORT ON ERROR DIRECT;
CREATE TABLE vai_test.out (id INT, category VARCHAR(200), probability FLOAT);
S
# One query for each list of categories
q "SELECT DISTINCT categories FROM vai_test.ref" | while IFS= read -r list; do
    q "INSERT INTO vai_test.out SELECT vai.classify(id, body USING PARAMETERS categories = '${list//\'/\'\'}') OVER (PARTITION BEST) FROM vai_test.ref
       WHERE categories = '${list//\'/\'\'}'; COMMIT" | grep -i error
done
R="$(q "SELECT n || ' texts, ' || same || ' with the category of the reference, largest difference of a probability ' || largest::NUMERIC(9,7) || CASE WHEN same = n AND largest < 0.001 THEN ' yes' ELSE ' no' END
        FROM (SELECT COUNT(*) AS n, SUM(COALESCE(o.category = r.answer, FALSE)::INT) AS same, MAX(ABS(o.probability - r.probability)) AS largest
        FROM vai_test.ref r LEFT JOIN vai_test.out o USING (id)) x")"
result "${R##* }" "classify: ${R% *}"

is "NULL and blank texts give NULL, an id may be NULL" "1|f|f;2|t|t;3|t|t;4|t|t;|f|f;" \
   "SELECT LISTAGG(COALESCE(id::VARCHAR, '') || '|' || (category IS NULL)::CHAR || '|' || (probability IS NULL)::CHAR || ';' USING PARAMETERS separator = '')
    FROM (SELECT * FROM (SELECT vai.classify(id, t $C) OVER (PARTITION BEST) FROM (SELECT 1 AS id, 'My parcel is lost'::VARCHAR AS t UNION ALL SELECT 2, NULL
    UNION ALL SELECT 3, '' UNION ALL SELECT 4, E' \t\n' UNION ALL SELECT NULL, 'I want my money back') x) y ORDER BY COALESCE(id, 9)) z"
is "the id can be a VARCHAR, the text a LONG VARCHAR; spaces around names are removed" "key 1|delivery problem" \
   "SELECT id, category FROM (SELECT vai.classify('key 1'::VARCHAR, 'My parcel has not arrived'::LONG VARCHAR USING PARAMETERS categories = ' delivery problem | refund ') OVER ()) x"
is "a rare quote, Hebrew names" "f|t" "SELECT category IS NULL, probability BETWEEN 0.5 AND 1 FROM (SELECT vai.classify(1, 'החבילה לא הגיעה'::VARCHAR
    USING PARAMETERS categories = 'בעיה במשלוח|it''s \"odd\"') OVER ()) x"
[ "$(q "SELECT COUNT(*) FROM user_libraries WHERE schema_name = 'vai' AND lib_name = 'vai_lib'")" = 0 ] ||   # the main library is not needed
    is "embed and classify in one session" "t|t" "SELECT vai.embed('x') IS NOT NULL, category IS NOT NULL FROM (SELECT vai.classify(1, 'My parcel is lost'::VARCHAR $C) OVER ()) x"

one() { echo "SELECT vai.classify(1, 'x'::VARCHAR USING PARAMETERS categories = $1) OVER ()"; }
has "no categories" "at least two categories" "SELECT vai.classify(1, 'x'::VARCHAR) OVER ()"
has "one category" "at least two categories" "$(one "'refund'")"
has "categories = NULL" "cannot be NULL" "$(one "NULL")"
has "an empty name" "category 2 is empty" "$(one "'refund||x'")"
has "a name that is there twice" "is there twice" "$(one "'refund|x|refund'")"
has "a special token in a name" "contains [L]" "$(one "'refund|[L] x'")"
has "too many categories" "the categories are too long" "$(one "'$(seq -s '|' 1 400)'")"
has "max_tokens too large" "max_tokens must be from 1 to 1024" "$(one "'a|b', max_tokens = 1025")"
has "max_tokens too small" "must be left for the text" "$(one "'a|b', max_tokens = 20")"
has "one argument" "two arguments are needed" "SELECT vai.classify(1 $C) OVER ()"
has "a number as text" "must be a text" "SELECT vai.classify(1, 2 $C) OVER ()"

cancel "a canceled classify" "SELECT COUNT(category) FROM (SELECT vai.classify(a.id, a.body $C) OVER (PARTITION BEST) FROM vai_test.ref a CROSS JOIN vai_test.ref b) x"
is "a query after the cancel" "delivery problem" "SELECT category FROM (SELECT vai.classify(1, 'My parcel has not arrived.'::VARCHAR $C) OVER ()) x"
finish classify
