-- Removes the functions, the libraries with their model files (vai.classify and vai.rerank too), the generated rules of the
-- concept pack, and the schema. Keeps your tables and vectors.
--
-- Never use DROP LIBRARY ... CASCADE here: it also drops every table with a column DEFAULT vai.embed(...) or vai.matches(...),
-- the whole table with its rows (seen with Vertica 26.4). Without CASCADE, Vertica stops and names the table. Then:
--   ALTER TABLE ... ALTER COLUMN ... DROP DEFAULT;      -- the vectors stay
-- and run this again.
\set ON_ERROR_STOP on

DROP FUNCTION IF EXISTS vai.embed(VARCHAR);
DROP FUNCTION IF EXISTS vai.embed(LONG VARCHAR);
DROP TRANSFORM FUNCTION IF EXISTS vai.embed_rows();
-- FLOAT[] is the only name that DROP FUNCTION accepts for an ARRAY[FLOAT] argument.
DROP TRANSFORM FUNCTION IF EXISTS vai.learn(FLOAT[], BOOLEAN);
DROP TRANSFORM FUNCTION IF EXISTS vai.learn(FLOAT[], VARCHAR);
DROP FUNCTION IF EXISTS vai.predict(FLOAT[], VARCHAR);
DROP FUNCTION IF EXISTS vai.matches(FLOAT[], VARCHAR);
DROP FUNCTION IF EXISTS vai.category(FLOAT[], VARCHAR);
DROP TRANSFORM FUNCTION IF EXISTS vai.suggest();
DROP LIBRARY IF EXISTS vai.vai_lib;
DROP TRANSFORM FUNCTION IF EXISTS vai.classify();
DROP LIBRARY IF EXISTS vai.vai_classify_lib;
DROP TRANSFORM FUNCTION IF EXISTS vai.rerank();
DROP LIBRARY IF EXISTS vai.vai_rerank_lib;
DROP TABLE IF EXISTS vai.concept_rules;
DROP SCHEMA IF EXISTS vai;
