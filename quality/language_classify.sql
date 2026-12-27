-- vai.classify on the rows of language.py, in the schema of language_choice.sql before it is dropped, or after loading the same table
SELECT 'classify' AS method, COUNT(*) AS n, ROUND(100 * AVG((k.category = c.category)::INT), 1) AS percent_right
FROM (SELECT vai.classify(id, body USING PARAMETERS categories = 'alarm clock|calendar|weather|email|cooking|travel and transport|news|lists') OVER (PARTITION BY MOD(HASH(id), 16)) FROM choice WHERE kind = 'test') k JOIN choice c USING (id);
