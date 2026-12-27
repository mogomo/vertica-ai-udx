#!/usr/bin/env bash
# Tests of vai.learn, vai.predict, vai.matches, vai.category and vai.suggest, after make deploy.
#
#   tests/sql/learn.sh [MODEL]     default: e5-small
#
# The texts are the first 140 of the embedding tests: ten messages of customers in 14 languages. Text id % 10 has
# the same meaning in every language; 4 asks for a refund and 7 says that the invoice is wrong.
. "$(dirname "$0")/lib.sh"
MODEL="${1:-e5-small}"
P="USING PARAMETERS model = '$MODEL'"

vsql -X -q -v ON_ERROR_STOP=1 >/dev/null <<S || exit 1
CREATE SCHEMA vai_test;
CREATE TABLE vai_test.ref (id INT, body LONG VARCHAR(100000), vec VARCHAR(65000)) SEGMENTED BY HASH(id) ALL NODES;
COPY vai_test.ref FROM LOCAL 'tests/data/reference_e5-small.txt.gz' GZIP DELIMITER E'\001' RECORD TERMINATOR E'\002' NO ESCAPE NULL 'none' ABORT ON ERROR DIRECT;
CREATE TABLE vai_test.msg AS SELECT id, id % 10 IN (4, 7) AS money, id // 10 % 2 = 0 AS marked, vec
    FROM (SELECT vai.embed_rows(id, body $P) OVER (PARTITION BEST) FROM vai_test.ref WHERE id < 140) e;
-- The names have a space, a comma, quotes, %, = and Hebrew letters.
CREATE TABLE vai_test.names (n INT, name VARCHAR(40));
INSERT INTO vai_test.names SELECT 0, 'a, b' UNION ALL SELECT 1, 'it''s "new"' UNION ALL SELECT 2, '100% = all' UNION ALL SELECT 3, 'החזר כספי' UNION ALL SELECT 4, 'refund'
    UNION ALL SELECT 5, ' end ' UNION ALL SELECT 6, 'Refund' UNION ALL SELECT 7, 'invoice' UNION ALL SELECT 8, 'x' UNION ALL SELECT 9, 'weights=';
CREATE TABLE vai_test.ten AS SELECT m.id, name, marked, vec FROM vai_test.msg m JOIN vai_test.names ON n = m.id % 10;
CREATE TABLE vai_test.rules AS SELECT 'money' AS name, * FROM (SELECT vai.learn(vec, money $P) OVER () FROM vai_test.msg WHERE marked) r;
CREATE TABLE vai_test.crules AS SELECT * FROM (SELECT vai.learn(vec, name $P) OVER () FROM vai_test.ten WHERE marked) r;
S
RULE="(SELECT rule FROM vai_test.rules WHERE name = 'money')"

echo "== $MODEL"
is "learn: 70 examples, 14 positive, cv_f1 is there" "70|14|t|t" "SELECT examples, positives, cv_f1 BETWEEN 0.5 AND 1, rule LIKE 'vai-rule 1 model=$MODEL %' FROM vai_test.rules"
R="$(q "SELECT COUNT(*) FROM vai_test.msg WHERE NOT marked AND vai.matches(vec, $RULE) = money")"
[ "${R:-0}" -ge 63 ] 2>/dev/null && result yes "matches: $R of 70 right in the 7 other languages" || result no "matches: $R of 70 right"
is "GROUP BY on matches, with the rule from a table" "f|t" "SELECT MIN(m)::BOOLEAN, MAX(m)::BOOLEAN FROM (SELECT m::INT AS m, COUNT(*) FROM
    (SELECT vai.matches(vec, $RULE) AS m FROM vai_test.msg) x GROUP BY m) y"
is "matches is predict at the threshold; probabilities are from 0 to 1" "140" "SELECT COUNT(*) FROM vai_test.msg WHERE
    vai.matches(vec, $RULE) = (vai.predict(vec, $RULE) >= 0.5) AND vai.predict(vec, $RULE) BETWEEN 0 AND 1"
is "the length of a vector does not matter" "t" "SELECT ABS(vai.predict(ARRAY[3.0, 4.0]::ARRAY[FLOAT], r) - vai.predict(ARRAY[0.3, 0.4]::ARRAY[FLOAT], r)) < 1e-12
    FROM (SELECT 'vai-rule 1 model=- dimensions=2 threshold=0.5 bias=1 weights=1,2 end'::VARCHAR AS r) x"
is "predict computes 1 / (1 + exp(-(bias + weights * unit vector)))" "t" "SELECT ABS(vai.predict(ARRAY[3.0, 4.0]::ARRAY[FLOAT],
    'vai-rule 1 model=- dimensions=2 threshold=0.5 bias=1 weights=1,2 end') - 1 / (1 + EXP(-3.2))) < 1e-12"

is "rows without a vector or a label do not count" "70|14" "SELECT examples, positives FROM (SELECT vai.learn(vec, l) OVER () FROM
    (SELECT vec, money AS l FROM vai_test.msg WHERE marked UNION ALL SELECT NULL, TRUE UNION ALL SELECT vec, NULL FROM vai_test.msg) x) y"
is "NULL, and a vector without direction, give NULL" "t|t|t|t" "SELECT vai.predict(NULL::ARRAY[FLOAT], r) IS NULL, vai.matches(v, NULL::VARCHAR) IS NULL,
    vai.predict(ARRAY[0.0, 0.0]::ARRAY[FLOAT], r) IS NULL, vai.matches(ARRAY[1.0, NULL]::ARRAY[FLOAT], r) IS NULL
    FROM (SELECT ARRAY[1.0, 1.0]::ARRAY[FLOAT] AS v, 'vai-rule 1 model=- dimensions=2 threshold=0.5 bias=0 weights=1,2 end'::VARCHAR AS r) x"
is "PARTITION BY learns one rule per group, the same as alone" "2|140|1" "SELECT COUNT(*), SUM(examples), SUM((l.rule = r.rule)::INT) FROM
    (SELECT topic, vai.learn(vec, label $P) OVER (PARTITION BY topic) FROM (SELECT 'money' AS topic, vec, money AS label FROM vai_test.msg WHERE marked
     UNION ALL SELECT 'refund', vec, id % 10 = 4 FROM vai_test.msg WHERE marked) x) l CROSS JOIN (SELECT rule FROM vai_test.rules) r"
is "several rules in one query" "2|280" "SELECT COUNT(DISTINCT name), COUNT(vai.predict(vec, rule)) FROM vai_test.msg CROSS JOIN
    (SELECT 'a' AS name, rule FROM vai_test.rules UNION ALL SELECT 'b', REPLACE(rule, 'threshold=0.5', 'threshold=0.9') FROM vai_test.rules) r"

has "one class only" "there are 14 with label true and 0 with label false" "SELECT vai.learn(vec, money) OVER () FROM vai_test.msg WHERE marked AND money"
has "vectors of different models" "different lengths" "SELECT vai.learn(v, l) OVER () FROM (SELECT ARRAY[1.0, 2.0]::ARRAY[FLOAT] AS v, TRUE AS l UNION ALL
    SELECT ARRAY[1.0]::ARRAY[FLOAT], FALSE) x"
has "a vector of zeros in learn" "length zero" "SELECT vai.learn(ARRAY[0.0]::ARRAY[FLOAT], TRUE) OVER ()"
has "wrong dimensions" "the vector has 2 elements, the rule needs " "SELECT vai.predict(ARRAY[1.0, 2.0]::ARRAY[FLOAT], $RULE)"
has "a rule cut off" "not a valid rule" "SELECT vai.matches(vec, LEFT(rule, 1000)) FROM vai_test.msg CROSS JOIN vai_test.rules"
has "a text that is no rule" "Rules come from vai.learn" "SELECT vai.predict(vec, 'churn') FROM vai_test.msg"

CRULE="(SELECT rule FROM vai_test.crules)"
is "learn with 10 categories: 70 examples, cv_accuracy is there" "70|10|t|t" "SELECT examples, categories, cv_accuracy BETWEEN 0.5 AND 1, rule LIKE 'vai-rule 2 model=$MODEL %' FROM vai_test.crules"
R="$(q "SELECT COUNT(*) FROM vai_test.ten WHERE NOT marked AND vai.category(vec, $CRULE) = name")"
[ "${R:-0}" -ge 63 ] 2>/dev/null && result yes "category: $R of 70 right in the 7 other languages" || result no "category: $R of 70 right"
is "all names come back unchanged" "10|10" "SELECT COUNT(DISTINCT c), COUNT(DISTINCT n) FROM (SELECT vai.category(vec, $CRULE) AS c FROM vai_test.ten) x LEFT JOIN vai_test.names ON c = name"
is "category for GROUP BY; predict gives its probability" "10|t|t" "SELECT COUNT(*), MIN(p) > 0.1, MAX(p) <= 1 FROM (SELECT c, AVG(p) AS p FROM
    (SELECT vai.category(vec, rule) AS c, vai.predict(vec, rule) AS p FROM vai_test.ten CROSS JOIN vai_test.crules) x GROUP BY c) y"
is "categories: rows without a vector or a label do not count, any order" "70|t" "SELECT l.examples, l.rule = r.rule FROM (SELECT vai.learn(vec, name $P) OVER (ORDER BY name) FROM
    (SELECT vec, name FROM vai_test.ten WHERE marked UNION ALL SELECT NULL, 'zzz' UNION ALL SELECT vec, NULL FROM vai_test.ten) x) l CROSS JOIN vai_test.crules r"
TWO="(SELECT m.*, CASE WHEN money THEN 'yes' ELSE 'no' END AS yn FROM vai_test.msg m)"
R="$(q "SELECT COUNT(*) FROM $TWO m CROSS JOIN (SELECT vai.learn(vec, yn) OVER () FROM $TWO m WHERE marked) r WHERE vai.matches(vec, $RULE) = (vai.category(vec, r.rule) = 'yes')")"
[ "${R:-0}" -ge 133 ] 2>/dev/null && result yes "two categories: $R of 140 as with yes or no" || result no "two categories: $R of 140 as with yes or no"
is "category: NULL, and a vector without direction, give NULL" "t|t|t|t" "SELECT vai.category(NULL::ARRAY[FLOAT], rule) IS NULL, vai.category(vec, NULL::VARCHAR) IS NULL,
    vai.category(ARRAY[0.0$(printf ',0.0%.0s' {1..383})]::ARRAY[FLOAT], rule) IS NULL, vai.predict(ARRAY[NULL$(printf ',0.0%.0s' {1..383})]::ARRAY[FLOAT], rule) IS NULL
    FROM vai_test.crules CROSS JOIN vai_test.ten WHERE id = 1"
has "matches with a rule for categories" "Use vai.category" "SELECT vai.matches(vec, $CRULE) FROM vai_test.msg"
has "category with a yes/no rule" "Use vai.matches" "SELECT vai.category(vec, $RULE) FROM vai_test.msg"
has "one category only" "examples have the label 'refund'" "SELECT vai.learn(vec, name) OVER () FROM vai_test.ten WHERE name = 'refund'"
has "an empty label" "a label is empty" "SELECT vai.learn(vec, '') OVER () FROM vai_test.ten"
has "a label that is too long" "a label has 200 bytes" "SELECT vai.learn(vec, REPEAT('x', 200)) OVER () FROM vai_test.ten"
has "too many categories" "too many categories: the rule for 140" "SELECT vai.learn(vec, id::VARCHAR) OVER () FROM vai_test.ten"
has "a category rule cut off" "not a valid rule" "SELECT vai.category(vec, LEFT(rule, 1000)) FROM vai_test.ten CROSS JOIN vai_test.crules"
has "a category rule that was changed" "not a valid rule" "SELECT vai.category(vec, REPLACE(rule, 'refund', 'zebra')) FROM vai_test.ten CROSS JOIN vai_test.crules"

SCORES="(SELECT id, vai.predict(vec, $RULE) AS p FROM vai_test.msg WHERE NOT marked)"
is "suggest: 5 unsure, 2 high, 3 random, no row twice, none that is marked" "5|2|3|10|0" "SELECT SUM((reason = 'unsure')::INT), SUM((reason = 'high')::INT), SUM((reason = 'random')::INT),
    COUNT(DISTINCT s.id), SUM(marked::INT) FROM (SELECT vai.suggest(id, p) OVER () FROM $SCORES x) s JOIN vai_test.msg USING (id)"
is "suggest: the nearest to 0.5 and the highest" "5|2" "SELECT SUM((s.reason = 'unsure' AND r.near <= 5)::INT), SUM((s.reason = 'high' AND r.top <= 7)::INT) FROM
    (SELECT vai.suggest(id, p) OVER () FROM $SCORES x) s JOIN (SELECT id, RANK() OVER (ORDER BY ABS(p - 0.5)) AS near, RANK() OVER (ORDER BY p DESC) AS top
    FROM $SCORES y) r USING (id)"
is "suggest: first round with a similarity" "0|10|10" "SELECT SUM((reason = 'unsure')::INT), SUM((reason = 'high')::INT), SUM((reason = 'random')::INT) FROM
    (SELECT vai.suggest(id, s USING PARAMETERS n = 20, first = TRUE) OVER () FROM (SELECT id, COSINE_SIMILARITY(vec, vai.embed('refund' $P)) * 2 AS s
    FROM vai_test.msg) x) y"
is "suggest: the same rows in every run and order" "10" "SELECT COUNT(*) FROM (SELECT vai.suggest(id, p) OVER () FROM $SCORES x) a JOIN
    (SELECT vai.suggest(id, p) OVER (ORDER BY p) FROM $SCORES x) b ON a.id = b.id AND a.reason = b.reason"
is "suggest: an id of type VARCHAR, rows with NULL are left out" "3" "SELECT COUNT(id) FROM (SELECT vai.suggest(id, p) OVER () FROM (SELECT 'a'::VARCHAR AS id, 0.1::FLOAT AS p
    UNION ALL SELECT 'bb', 0.2 UNION ALL SELECT 'c', 0.3 UNION ALL SELECT NULL, 0.4 UNION ALL SELECT 'e', NULL) x) y"
has "suggest: a similarity without first" "must be a probability" "SELECT vai.suggest(1, 2.5::FLOAT) OVER ()"
has "suggest: bad n" "n must be from 1 to 1000" "SELECT vai.suggest(1, 0.5::FLOAT USING PARAMETERS n = 0) OVER ()"

# Random vectors, few positive ones and as many examples as learn accepts: 20 seconds and more.
cancel "a canceled learn" "SELECT vai.learn(vec, HASH(rn) % 200 = 0) OVER () FROM (SELECT ARRAY[$(printf 'RANDOM()-0.5,%.0s' {1..383})0.1]::ARRAY[FLOAT] AS vec,
    ROW_NUMBER() OVER () AS rn FROM vai_test.msg a CROSS JOIN vai_test.msg b CROSS JOIN (SELECT 1 UNION ALL SELECT 2) c LIMIT 26000) x"
is "a query after the cancel" "70" "SELECT examples FROM (SELECT vai.learn(vec, money) OVER () FROM vai_test.msg WHERE marked) x"
finish learn
