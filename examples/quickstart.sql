-- The quick start of README.md. Run it with: vsql -f examples/quickstart.sql
-- It works in a schema of its own, vai_demo, and leaves it there. Remove it with: DROP SCHEMA vai_demo CASCADE;
\set ON_ERROR_STOP on
CREATE SCHEMA IF NOT EXISTS vai_demo;
SET SEARCH_PATH TO vai_demo, public;

DROP TABLE IF EXISTS tickets, examples, rules;
CREATE TABLE tickets (id INT, body VARCHAR(4000), vec ARRAY[FLOAT, 384] DEFAULT vai.embed(body));
COPY tickets (id, body) FROM STDIN DELIMITER '|' ABORT ON ERROR;
1|My parcel never arrived
2|The box was empty when I opened it
3|Mein Paket ist seit zwei Wochen verschwunden
4|You charged my card twice for one order
5|I was billed for a plan I cancelled in March
6|La facture de ce mois est fausse
7|I forgot my password and the reset mail does not come
8|The app says my account is locked
9|Je ne peux plus me connecter
10|Thank you, the technician was great
11|Where is my order? It should have been here on Monday
12|Why is there an extra fee on my invoice?
\.

\echo '1. Search by meaning, in any language'
SELECT id, body, ROUND(COSINE_SIMILARITY(vec, vai.embed('delivery problem')), 2) AS similarity
FROM tickets ORDER BY similarity DESC LIMIT 4;

\echo '2. Learn from marked examples, then sort all tickets into categories'
CREATE TABLE examples (body VARCHAR(4000), topic VARCHAR(50), vec ARRAY[FLOAT, 384] DEFAULT vai.embed(body));
COPY examples (body, topic) FROM STDIN DELIMITER '|' ABORT ON ERROR;
The courier never came|delivery
My order is three days late|delivery
Package marked as delivered but nothing is here|delivery
They sent the wrong item|delivery
The parcel arrived damaged|delivery
You took the money twice|billing
The amount on my invoice is wrong|billing
Why did my monthly price go up?|billing
I cancelled but you still charge me|billing
There is a fee I do not understand|billing
I cannot log in|login
The password reset link does not work|login
My account is locked|login
The code for signing in never arrives|login
It says my user name does not exist|login
\.
CREATE TABLE rules (name VARCHAR(100), rule VARCHAR(65000));
INSERT INTO rules SELECT 'topic', rule FROM (SELECT vai.learn(vec, topic) OVER () FROM examples) r;
COMMIT;

SELECT t.id, t.body, vai.category(t.vec, r.rule) AS topic, ROUND(vai.predict(t.vec, r.rule), 2) AS probability
FROM tickets t CROSS JOIN rules r WHERE r.name = 'topic' ORDER BY t.id;
