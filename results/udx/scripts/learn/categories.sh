#!/usr/bin/env bash
# learn with several categories, in SQL only. Usage: categories.sh choice.csv
# choice.csv: id, data set, test (true or false), category, text; fields end with 0x01, rows with 0x02. Made by make_choice.py.
# Leaves the schema vai_cat for speed_categories.sql.
set -euo pipefail
vsql -X -q -A -t -v ON_ERROR_STOP=1 <<S
CREATE SCHEMA vai_cat;
CREATE TABLE vai_cat.raw (id INT, ds VARCHAR(20), test BOOLEAN, category VARCHAR(100), body VARCHAR(2000)) SEGMENTED BY HASH(id) ALL NODES;
COPY vai_cat.raw FROM LOCAL '$1' DELIMITER E'\001' RECORD TERMINATOR E'\002' NO ESCAPE ABORT ON ERROR DIRECT;
CREATE TABLE vai_cat.t AS SELECT r.id, ds, test, category, e.vec FROM vai_cat.raw r JOIN (SELECT vai.embed_rows(id, body) OVER (PARTITION BEST) FROM vai_cat.raw) e USING (id);
CREATE TABLE vai_cat.rules AS SELECT * FROM (SELECT ds, vai.learn(vec, category USING PARAMETERS model = 'minilm') OVER (PARTITION BY ds) FROM vai_cat.t WHERE NOT test) x;
CREATE TABLE vai_cat.answers AS SELECT t.ds, category, vai.category(vec, rule) AS answer, vai.predict(vec, rule) AS p FROM vai_cat.t JOIN vai_cat.rules r ON t.ds = r.ds WHERE test;
SELECT r.ds || ': ' || categories || ' categories, ' || examples || ' examples, cv_accuracy ' || cv_accuracy::NUMERIC(5,3) || ', rule ' || LENGTH(rule) || ' bytes; test rows ' || n
    || ', right ' || (100 * ok)::NUMERIC(5,1) || '%; of the ' || sure || ' with a probability of at least 0.5: ' || (100 * ok_sure)::NUMERIC(5,1) || '%'
  FROM vai_cat.rules r JOIN (SELECT ds, COUNT(*) AS n, AVG((answer = category)::INT) AS ok, SUM((p >= 0.5)::INT) AS sure, AVG(CASE WHEN p >= 0.5 THEN (answer = category)::INT END) AS ok_sure
  FROM vai_cat.answers GROUP BY ds) a ON a.ds = r.ds ORDER BY 1;
SELECT 'mean: ' || AVG(ok)::NUMERIC(5,1) || '%' FROM (SELECT ds, 100 * AVG((answer = category)::INT) AS ok FROM vai_cat.answers GROUP BY ds) a;
S
