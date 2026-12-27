-- Every function of vai on one small set of support tickets. All examples of README.md and BLOG.md come from this file.
-- Run it with: vsql -f examples/all_functions.sql
-- Parts 10 and 11 need the optional libraries (vai.classify, vai.rerank), part 12 needs scripts/install_concepts.sh.
-- It works in a schema of its own, vai_demo, and leaves it there. Remove it with: DROP SCHEMA vai_demo CASCADE;
\set ON_ERROR_STOP on
\pset footer off
CREATE SCHEMA IF NOT EXISTS vai_demo;
SET SEARCH_PATH TO vai_demo, public;
DROP TABLE IF EXISTS tickets, new_tickets, ticket_vec, marks, topics, rules, articles CASCADE;

\echo '== 1. the data, and a search for characters'
CREATE TABLE tickets (id INT, region VARCHAR(10), body VARCHAR(4000), vec ARRAY[FLOAT, 384] DEFAULT vai.embed(body));
COPY tickets (id, region, body) FROM STDIN DELIMITER '|' ABORT ON ERROR;
1|North|My parcel never arrived
2|South|The box was empty when I opened it
3|North|Mein Paket ist seit zwei Wochen verschwunden
4|South|You charged my card twice for one order
5|North|I am moving to another provider next month
6|East|La facture de ce mois est fausse
7|South|I forgot my password and the reset mail does not come
8|East|The app says my account is locked
9|North|Je ne peux plus me connecter
10|East|Thank you, the technician was great
11|South|Where is my order? It should have been here on Monday
12|North|Why is there an extra fee on my invoice?
13|East|Please close my account, I have had enough
14|South|Ich kündige meinen Vertrag zum Monatsende
15|East|Your competitor offers the same for half the price, so goodbye
16|North|How do I cancel one item in my order?
17|East|החלטתי לעבור לחברה אחרת
18|South|החבילה שלי עדיין לא הגיעה
19|North|أريد إنهاء عقدي والانتقال إلى شركة أخرى
20|East|لا أستطيع الدخول إلى حسابي
\.
SELECT id, body FROM tickets WHERE body ILIKE '%cancel%';

\echo '== 2. vai.embed'
SELECT id, ROUND(COSINE_SIMILARITY(vec, vai.embed('I cannot log in to my account')), 2) AS similarity, body
FROM tickets ORDER BY similarity DESC LIMIT 4;

\echo '== 3. vai.embed_rows'
CREATE TABLE new_tickets (id INT, body VARCHAR(4000));
INSERT INTO new_tickets SELECT 101, 'The courier left my parcel in the rain' UNION ALL SELECT 102, 'I want to stop my subscription';
CREATE TABLE ticket_vec AS SELECT vai.embed_rows(id, body) OVER (PARTITION BEST) FROM new_tickets;
SELECT id, ARRAY_LENGTH(vec) AS dimensions, ROUND(vec[0], 3) AS first_number, ROUND(vec[1], 3) AS second_number FROM ticket_vec ORDER BY id;

\echo '== 4. vai.suggest, first round'
SELECT s.id, s.reason, ROUND(s.score, 2) AS score, t.body
FROM (SELECT vai.suggest(id, COSINE_SIMILARITY(vec, vai.embed('I want to leave and cancel my contract'))
             USING PARAMETERS n = 6, first = true) OVER () FROM tickets) s
JOIN tickets t USING (id) ORDER BY s.reason, s.score DESC;

\echo '== 5. vai.learn, yes or no'
CREATE TABLE marks (body VARCHAR(4000), leaves BOOLEAN, vec ARRAY[FLOAT, 384] DEFAULT vai.embed(body));
COPY marks (body, leaves) FROM STDIN DELIMITER '|' ABORT ON ERROR;
I want to cancel my subscription|t
Please end my contract, I found something cheaper|t
I am switching to another company|t
This was my last order with you|t
Delete my account, I will not come back|t
We decided not to renew|t
How can I terminate the agreement?|t
Goodbye, I am done with your service|t
The parcel is late|f
I cannot log in|f
There is a mistake on my bill|f
Can I cancel a single product in my basket?|f
Thanks for the quick help|f
My screen stays black|f
When do you open on Sunday?|f
How do I change my address?|f
You sent me the wrong colour|f
I would like to order a second one|f
\.
CREATE TABLE rules (name VARCHAR(100), rule VARCHAR(65000));
INSERT INTO rules SELECT 'wants to leave', rule FROM (SELECT vai.learn(vec, leaves) OVER () FROM marks) r;
COMMIT;
SELECT examples, positives, ROUND(cv_f1, 2) AS cv_f1, SUBSTR(rule, 1, 60) AS rule_starts_with
FROM (SELECT vai.learn(vec, leaves) OVER () FROM marks) r;

\echo '== 6. vai.predict'
SELECT id, vai.matches(vec, rule) AS leaves, ROUND(vai.predict(vec, rule), 2) AS probability, body
FROM tickets CROSS JOIN rules WHERE name = 'wants to leave' ORDER BY probability DESC LIMIT 9;

\echo '== 7. vai.suggest, next round'
SELECT s.id, s.reason, ROUND(s.score, 2) AS score, t.body
FROM (SELECT vai.suggest(id, vai.predict(vec, rule) USING PARAMETERS n = 4) OVER ()
      FROM tickets CROSS JOIN rules WHERE name = 'wants to leave') s
JOIN tickets t USING (id) ORDER BY s.reason DESC, s.id;

\echo '== 8. learn again, vai.matches'
INSERT INTO marks (body, leaves, vec) SELECT body, id = 19, vec FROM tickets WHERE id IN (2, 9, 18, 19);
UPDATE rules SET rule = (SELECT rule FROM (SELECT vai.learn(vec, leaves) OVER () FROM marks) r) WHERE name = 'wants to leave';
COMMIT;
SELECT region, COUNT(*) AS tickets_at_risk
FROM tickets WHERE vai.matches(vec, (SELECT rule FROM rules WHERE name = 'wants to leave')) GROUP BY region ORDER BY region;
SELECT id, region, body FROM tickets WHERE vai.matches(vec, (SELECT rule FROM rules WHERE name = 'wants to leave')) ORDER BY id;

\echo '== 9. vai.learn with categories, vai.category'
CREATE TABLE topics (body VARCHAR(4000), topic VARCHAR(50), vec ARRAY[FLOAT, 384] DEFAULT vai.embed(body));
COPY topics (body, topic) FROM STDIN DELIMITER '|' ABORT ON ERROR;
The courier never came|delivery
My order is three days late|delivery
Package marked as delivered but nothing is here|delivery
They sent the wrong item|delivery
The parcel arrived damaged|delivery
You took the money twice|billing
The amount on my invoice is wrong|billing
Why did my monthly price go up?|billing
I paid but you still send reminders|billing
There is a fee I do not understand|billing
I cannot log in|login
The password reset link does not work|login
My account is locked|login
The code for signing in never arrives|login
It says my user name does not exist|login
I want to cancel my subscription|leaving
Please end my contract|leaving
I am switching to another company|leaving
We decided not to renew|leaving
Delete my account, I will not come back|leaving
\.
INSERT INTO rules SELECT 'topic', rule FROM (SELECT vai.learn(vec, topic) OVER () FROM topics) r;
COMMIT;
SELECT examples, categories, ROUND(cv_accuracy, 2) AS cv_accuracy FROM (SELECT vai.learn(vec, topic) OVER () FROM topics) r;
SELECT id, vai.category(vec, rule) AS topic, ROUND(vai.predict(vec, rule), 2) AS probability, body
FROM tickets CROSS JOIN rules WHERE name = 'topic' ORDER BY id;

\echo '== 10. vai.classify'
SELECT c.id, c.category, ROUND(c.probability, 2) AS probability, t.body
FROM (SELECT vai.classify(id, body USING PARAMETERS categories = 'delivery problem|invoice or payment|login problem|customer wants to leave')
             OVER (PARTITION BY MOD(HASH(id), 16)) FROM tickets) c
JOIN tickets t USING (id) ORDER BY c.id;

\echo '== 11. vai.rerank'
CREATE TABLE articles (id INT, body VARCHAR(4000), vec ARRAY[FLOAT, 384] DEFAULT vai.embed(body));
COPY articles (id, body) FROM STDIN DELIMITER '|' ABORT ON ERROR;
1|Refunds are paid to the card you used. The money is usually there five working days after we receive the item.
2|To ask for a refund, open the order and choose Return an item. You need the order number.
3|Items on sale can be exchanged but not refunded.
4|Delivery takes two to four working days. You get a message with a link to follow the parcel.
5|You can change the delivery address until the parcel leaves our warehouse.
6|If your card was charged twice, the second payment disappears by itself within three days.
7|To close your account, write to us from the address you signed up with.
8|Our shop is open from nine to six, Monday to Saturday.
\.
WITH q AS (SELECT query, vai.embed(query) AS query_vec FROM (SELECT 'How do I send something back?'::VARCHAR AS query) x),
     best AS (SELECT id, query, body, ROW_NUMBER() OVER (ORDER BY COSINE_SIMILARITY(vec, query_vec) DESC) AS place_before
              FROM articles CROSS JOIN q ORDER BY place_before LIMIT 6)
SELECT ROW_NUMBER() OVER (ORDER BY r.score DESC) AS place, b.place_before, ROUND(r.score, 3) AS score, SUBSTR(b.body, 1, 75) AS article
FROM (SELECT vai.rerank(id, query, body) OVER (PARTITION BY MOD(HASH(id), 16)) FROM best) r JOIN best b USING (id)
WHERE r.score IS NOT NULL ORDER BY place;

\echo '== 12. vai.concept_rules'
SELECT concept, version, model FROM vai.concept_rules ORDER BY concept;
SELECT s.id, s.reason, ROUND(s.score, 2) AS score, t.body
FROM (SELECT vai.suggest(id, vai.predict(vec, rule) USING PARAMETERS n = 6, first = true) OVER ()
      FROM tickets CROSS JOIN vai.concept_rules WHERE concept = 'churn_threat' AND model = 'e5-small') s
JOIN tickets t USING (id) ORDER BY s.reason, s.score DESC;
