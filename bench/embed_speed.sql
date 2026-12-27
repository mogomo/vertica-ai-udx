-- Speed of vai.embed_rows and vai.embed in Vertica: vsql -v model="'e5-small'" -f bench/embed_speed.sql   on a quiet machine
-- 40,000 different short messages of about 60 bytes in English, German, Hebrew and Arabic, and 4,000 of about 600 bytes. Vectors are computed and counted, not stored.
\set ON_ERROR_STOP on
\pset footer off
CREATE SCHEMA vai_tmp_speed; SET SEARCH_PATH TO vai_tmp_speed, public;
CREATE TABLE t (n INT, body VARCHAR(400));
COPY t FROM STDIN DELIMITER '|' ABORT ON ERROR;
0|My parcel has not arrived and nobody answers, order number
1|You charged my card twice this month, please check invoice
2|Ich kann mich seit gestern nicht mehr anmelden, Kundennummer
3|Bitte kündigen Sie meinen Vertrag zum Ende des Monats, Nummer
4|החבילה שלי עדיין לא הגיעה, מספר הזמנה
5|חויבתי פעמיים החודש, מספר חשבונית
6|لم يصل الطرد حتى الآن، رقم الطلب
7|لا أستطيع الدخول إلى حسابي، رقم العميل
\.
CREATE TABLE n AS SELECT ROW_NUMBER() OVER () AS i FROM (SELECT 1 FROM v_catalog.types a CROSS JOIN v_catalog.types b CROSS JOIN v_catalog.types c LIMIT 40000) x;
CREATE TABLE short AS SELECT i, (body || ' ' || 100000 + i)::VARCHAR(400) AS body FROM n JOIN t ON t.n = i % 8;
CREATE TABLE medium AS SELECT i // 10 AS i, LISTAGG(body USING PARAMETERS separator = '. ', max_length = 4000) AS body FROM short GROUP BY 1;
SELECT COUNT(*), AVG(LENGTH(body))::INT AS bytes FROM short;
SELECT COUNT(*), AVG(LENGTH(body))::INT AS bytes FROM medium;
SELECT COUNT(vec) FROM (SELECT vai.embed_rows(i, body USING PARAMETERS model = :model) OVER (PARTITION BEST) FROM (SELECT * FROM short LIMIT 200) s) x;
\timing
\echo 40,000 short texts, embed_rows
SELECT COUNT(vec) FROM (SELECT vai.embed_rows(i, body USING PARAMETERS model = :model) OVER (PARTITION BEST) FROM short) x;
\echo 4,001 longer texts, embed_rows
SELECT COUNT(vec) FROM (SELECT vai.embed_rows(i, body USING PARAMETERS model = :model) OVER (PARTITION BEST) FROM medium) x;
\echo 3,000 short texts, embed
SELECT COUNT(vai.embed(body USING PARAMETERS model = :model)) FROM (SELECT body FROM short LIMIT 3000) x;
\echo one search text
SELECT ARRAY_LENGTH(vai.embed('where is my refund' USING PARAMETERS model = :model));
SELECT ARRAY_LENGTH(vai.embed('how do I change my address' USING PARAMETERS model = :model));
\timing
DROP SCHEMA vai_tmp_speed CASCADE;
