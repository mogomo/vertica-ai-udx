#!/usr/bin/env bash
# Tests of scripts/install_concepts.sh and of the example in pack/README.md, after make deploy. Leaves the concept
# rules installed.
#
#   tests/sql/concepts.sh [MODEL]     default: e5-small
#
# The example runs on the first 140 texts of the embedding tests: ten messages of customers in 14 languages, none of
# them from the pack. Text id % 10 has the same meaning in every language; 4 asks for a refund.
TEST_SCHEMA=vai_concepts_test
. "$(dirname "$0")/lib.sh"
MODEL="${1:-e5-small}"
P="USING PARAMETERS model = '$MODEL'"
RULES="SELECT COUNT(*), COUNT(DISTINCT concept), SUM(HASH(concept, version, rule) % 1000000007) FROM vai.concept_rules WHERE model = '$MODEL' AND concept <> 'vai_test_own'"

echo "== $MODEL"
scripts/install_concepts.sh "$MODEL" >/dev/null || exit 1
FIRST="$(q "$RULES")"
case "$FIRST" in "10|10|"*) result yes "10 rules" ;; *) result no "10 rules: got '$FIRST'" ;; esac
q "INSERT INTO vai.concept_rules VALUES ('vai_test_own', '1', '$MODEL', 'own'); COMMIT" >/dev/null
scripts/install_concepts.sh "$MODEL" >/dev/null || exit 1
is "a second run gives the same rules" "$FIRST" "$RULES"
is "and keeps a rule that is not from the pack" "1" "SELECT COUNT(*) FROM vai.concept_rules WHERE concept = 'vai_test_own'"
q "DELETE FROM vai.concept_rules WHERE concept = 'vai_test_own'; COMMIT" >/dev/null

vsql -X -q -v ON_ERROR_STOP=1 >/dev/null <<S || exit 1
CREATE SCHEMA vai_concepts_test;
CREATE TABLE vai_concepts_test.pack (concept VARCHAR(100), label VARCHAR(10), kind VARCHAR(20), "text" VARCHAR(4000));
COPY vai_concepts_test.pack FROM LOCAL 'pack/concepts/*.jsonl' PARSER FJSONPARSER(record_terminator = E'\n', suppress_warnings = 'true') ABORT ON ERROR;
CREATE TABLE vai_concepts_test.typical AS SELECT vai.embed_rows(concept, "text" $P) OVER (PARTITION BEST) FROM vai_concepts_test.pack WHERE kind = 'typical';
CREATE TABLE vai_concepts_test.tickets (id INT, body LONG VARCHAR(100000), vec VARCHAR(65000));
COPY vai_concepts_test.tickets FROM LOCAL 'tests/data/reference_e5-small.txt.gz' GZIP DELIMITER E'\001' RECORD TERMINATOR E'\002' NO ESCAPE NULL 'none' ABORT ON ERROR;
CREATE TABLE vai_concepts_test.ticket_vec AS SELECT vai.embed_rows(id, body $P) OVER (PARTITION BEST) FROM vai_concepts_test.tickets WHERE id < 140;
CREATE TABLE vai_concepts_test.examples (id INT, label BOOLEAN);
-- Step 1 and 2 of the example. The person who marks is replaced by the known meaning of the texts.
INSERT INTO vai_concepts_test.examples SELECT id, id % 10 = 4 FROM (SELECT vai.suggest(id, score USING PARAMETERS n = 20, first = true) OVER ()
    FROM (SELECT id, vai.predict(vec, rule) AS score FROM vai_concepts_test.ticket_vec CROSS JOIN vai.concept_rules
          WHERE concept = 'refund_request' AND model = '$MODEL') t) s;
COMMIT;
-- Step 3
CREATE TABLE vai_concepts_test.my_rules AS SELECT 'refund' AS name, rule FROM
    (SELECT vai.learn(vec, label $P) OVER () FROM vai_concepts_test.ticket_vec JOIN vai_concepts_test.examples USING (id)) r;
S
is "every rule finds at least 90% of the typical positives of its concept" "10|10" "SELECT COUNT(*), SUM((part >= 0.9)::INT) FROM (SELECT concept, AVG(m::INT) AS part FROM
    (SELECT r.concept, vai.matches(t.vec, r.rule) AS m FROM vai_concepts_test.typical t JOIN vai.concept_rules r ON r.concept = t.id AND r.model = '$MODEL') x GROUP BY concept) y"
is "the example: 20 rows to mark" "20" "SELECT COUNT(*) FROM vai_concepts_test.examples"
R="$(q "SELECT SUM((m = refund)::INT) || ' of ' || COUNT(*) || ' right, ' || SUM((m AND refund)::INT) || ' of ' || SUM(refund::INT) || ' refunds found' FROM
    (SELECT id % 10 = 4 AS refund, vai.matches(vec, rule) AS m FROM vai_concepts_test.ticket_vec CROSS JOIN vai_concepts_test.my_rules
     WHERE id NOT IN (SELECT id FROM vai_concepts_test.examples)) x")"
read -r RIGHT _ _ _ FOUND _ REFUNDS _ <<< "$R"
[ "${RIGHT:-0}" -ge 110 ] 2>/dev/null && [ $((FOUND * 2)) -gt "$REFUNDS" ] && result yes "the example: other rows, $R" || result no "the example: other rows, $R"
finish concepts
