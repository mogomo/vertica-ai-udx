-- Search, with the files of language.py: vsql -v lang=ar -v dir=/path -f quality/language_search.sql
\set ON_ERROR_STOP on
\pset footer off
\set schema vai_tmp_search_:lang
CREATE SCHEMA :schema; SET SEARCH_PATH TO :schema, public;
CREATE TABLE passages (id INT, body VARCHAR(20000));
CREATE TABLE questions (id INT, passage INT, body VARCHAR(4000));
\set f '''':dir'/passages_':lang'.tsv'''
COPY passages FROM LOCAL :f DELIMITER E'\t' NO ESCAPE ABORT ON ERROR;
\set f '''':dir'/questions_':lang'.tsv'''
COPY questions FROM LOCAL :f DELIMITER E'\t' NO ESCAPE ABORT ON ERROR;
CREATE TABLE pv AS SELECT vai.embed_rows(id, body) OVER (PARTITION BEST) FROM passages;
CREATE TABLE qv AS SELECT vai.embed_rows(id, body) OVER (PARTITION BEST) FROM questions;
CREATE TABLE best AS SELECT q * 1000 + p AS id, q, p, place FROM (SELECT qv.id AS q, pv.id AS p, ROW_NUMBER() OVER (PARTITION BY qv.id ORDER BY COSINE_SIMILARITY(pv.vec, qv.vec) DESC) AS place FROM qv CROSS JOIN pv) x WHERE place <= 20;
CREATE TABLE s AS SELECT vai.rerank(b.id, q.body, p.body) OVER (PARTITION BY MOD(HASH(b.id), 16)) FROM best b JOIN questions q ON q.id = b.q JOIN passages p ON p.id = b.p;
SELECT 'search, nDCG@10' AS method, ROUND(100 * SUM(CASE WHEN place <= 10 THEN 1 / LOG(2, place + 1) END) / 150, 1) AS embed,
       ROUND(100 * SUM(CASE WHEN again <= 10 THEN 1 / LOG(2, again + 1) END) / 150, 1) AS with_rerank, ROUND(100 * COUNT(*) / 150, 1) AS among_20
FROM (SELECT b.q, b.p, b.place, ROW_NUMBER() OVER (PARTITION BY b.q ORDER BY s.score DESC, b.place) AS again FROM best b JOIN s USING (id)) x JOIN questions q ON q.id = x.q AND q.passage = x.p;
DROP SCHEMA :schema CASCADE;
