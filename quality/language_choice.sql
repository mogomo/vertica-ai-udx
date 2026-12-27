-- Categories, with the files of language.py: vsql -v lang=ar -v dir=/path -f quality/language_choice.sql
\set ON_ERROR_STOP on
\pset footer off
\set schema vai_tmp_choice_:lang
CREATE SCHEMA :schema; SET SEARCH_PATH TO :schema, public;
CREATE TABLE choice (id INT, kind VARCHAR(4), category VARCHAR(50), body VARCHAR(4000));
\set f '''':dir'/choice_':lang'.tsv'''
COPY choice FROM LOCAL :f DELIMITER E'\t' NO ESCAPE ABORT ON ERROR;
CREATE TABLE cv AS SELECT vai.embed_rows(id, body) OVER (PARTITION BEST) FROM choice;
CREATE TABLE r AS SELECT vai.learn(vec, category) OVER () FROM cv JOIN choice USING (id) WHERE kind = 'mark';
SELECT 'learn, category' AS method, COUNT(*) AS n, ROUND(100 * AVG((vai.category(vec, rule) = category)::INT), 1) AS percent_right
FROM cv JOIN choice USING (id) CROSS JOIN r WHERE kind = 'test';
DROP SCHEMA :schema CASCADE;
