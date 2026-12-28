# Who Wants to Leave? Teaching Vertica to Understand Text, Without an LLM

*A question about meaning, answered by ordinary SQL: with small open models that run inside the database, on the CPU.*

By Moshe Goldberg

---

It is Monday morning, and the head of customer service has a simple question: *how many of our customers are about to leave, and in which region?*

Everything needed for the answer is in the database. Every support ticket is a row, with a date, a region and the text that the customer wrote. So an analyst writes
the obvious query:

```sql
SELECT id, body FROM tickets WHERE body ILIKE '%cancel%';
```
```
 id |                 body
----+---------------------------------------
 16 | How do I cancel one item in my order?
```

One hit, and it is the wrong one. This customer wants to change an order, not to leave. The six customers in this small table who do want to leave wrote:

> *I am moving to another provider next month*
>
> *Please close my account, I have had enough*
>
> *Ich kündige meinen Vertrag zum Monatsende*
>
> *Your competitor offers the same for half the price, so goodbye*
>
> החלטתי לעבור לחברה אחרת
>
> أريد إنهاء عقدي والانتقال إلى شركة أخرى

None of them used the word "cancel". Three did not even write in English: the last two say in Hebrew "I decided to move to another company", and in Arabic "I want to end my
contract and move to another company". A person who reads these languages sees it at once. The database, which can add up a billion rows in a moment, does not.

This article is about closing that gap inside Vertica, without sending a single text to a large language model. At the end of it, the question from Monday morning is
this query, and the answer is right:

```sql
SELECT region, COUNT(*) AS tickets_at_risk
FROM tickets WHERE vai.matches(vec, (SELECT rule FROM rules WHERE name = 'wants to leave')) GROUP BY region ORDER BY region;
```
```
 region | tickets_at_risk
--------+-----------------
 East   |               3
 North  |               2
 South  |               1
```

**In this article:** [What is it](#what-is-it) · [The need](#the-need) · [The answer](#the-answer) · [How to install](#how-to-install) ·
[All functions](#all-functions) · [Disclaimer](#disclaimer)

## What is it

**vertica-ai-udx**, `vai` for short, is a demo: a library of functions for Vertica. After the installation they are called from SQL like any built-in function:

- `embed` and `embed_rows` turn texts into vectors, so that a query can search by meaning. We tested English, Hebrew and Arabic; the authors of the model name
  about 100 languages.
- `learn` turns a handful of marked examples into a rule. `matches`, `category` and `predict` apply it to every row.
- `suggest` tells you which rows are worth marking, so that you mark as few as possible.
- `classify` sorts texts into categories that you simply name.
- `rerank` puts the best answer to a question on top of the search results.

Behind them are small open models. The one for vectors has 118 MB, less than many phone apps. They run on the processors that Vertica already uses, on every
node, next to the data. There is no LLM server, no graphics card, no Python and no fee per call. No text leaves the database.

Vertica makes this possible with an old and underrated feature: the **UDx**, the user-defined extension. A library written in C++ becomes part of the database. It is called
from SQL, runs in parallel on all nodes, and follows the same privileges as everything else. Here it runs *fenced*, in a process of its own, so even a crash
in the library would not stop the database.

## The need

### Most of what customers say is text

Tickets, chats, reviews, survey answers, notes from the call centre: companies store all of it, and count almost none of it. The numbers around the text are analysed every
day. The text itself is read one row at a time, by people, when there is time.

A database offers two tools for it. `LIKE` compares characters. Full-text search compares words, which is better, but "provider", "goodbye" and "kündige" are
still three different words. Neither knows that all these customers mean the same thing.

### Why not simply ask an LLM?

Because of how the work is done. A large language model reads a text and answers a question about it, often very well. But it reads **every row again for every
question**. A local model with 26 billion parameters needed about half a second for one short message on our workstation. For 100,000 messages, one after another,
that is about 12 hours. Then somebody asks the next question, and it starts again.

A hosted model is faster, and brings other questions: a contract, a bill for every question, and a copy of your customers' words outside your database. For many companies, that
last point ends the discussion.

### Who decides what a question means?

This is the need that is easiest to miss. "Which customers want a refund?" sounds clear. Then you read real tickets. *You charged my card twice*: is that a
refund request, or a billing error? *Can I cancel one item?* Is that a cancellation?

There is no correct answer in any model. There is only the answer that your business uses. You could describe such borders in ever longer instructions. It is easier to
show them: this one yes, that one no.

## The answer

<p align="center"><img src="docs/how_it_works.png" width="560" alt="How it works in three steps. Load: a small model reads every ticket and stores its meaning, and similar meanings get similar colors. Teach: marked examples, yes or no, become one learned rule, wants_to_leave. Ask: WHERE vai.matches(ticket_meaning, wants_to_leave) finds the two tickets from subscribers who want to leave."></p>

*The whole idea in one picture: load, teach, ask. In the examples below, `ticket_text` is the column `body`, `ticket_meaning` is the column `vec`, and
`wants_to_leave` is the column `rule`. The 22 examples are the 18 of step 2 and the 4 of step 3.*

### Step 1: turn meaning into numbers, once

An embedding model reads a text and returns a vector: 384 numbers, a position on a map of meanings. Texts that mean similar things land close to each other, whatever
their words or language. In Vertica, the vector is one more column, and it fills itself:

```sql
CREATE TABLE tickets (id INT, region VARCHAR(10), body VARCHAR(4000), vec ARRAY[FLOAT, 384] DEFAULT vai.embed(body));
```

This is the only slow computation: about 1,700 short texts per second on one workstation, so about 10 minutes for a million. It happens once per text. After
that, every question works with the numbers and never reads the text again. The first thing you get is search by meaning:

```sql
SELECT id, ROUND(COSINE_SIMILARITY(vec, vai.embed('I cannot log in to my account')), 2) AS similarity, body
FROM tickets ORDER BY similarity DESC LIMIT 4;
```
```
 id | similarity |                         body
----+------------+-------------------------------------------------------
 20 |       0.95 | لا أستطيع الدخول إلى حسابي
  8 |       0.92 | The app says my account is locked
  9 |       0.91 | Je ne peux plus me connecter
  7 |        0.9 | I forgot my password and the reset mail does not come
```

An English question, and the best hit is Arabic, the third is French. All four customers have trouble getting into their account, and none of them wrote "log in".

### Step 2: teach your question by example

Similarity finds what *sounds* related. A business question needs a border between yes and no. So you mark examples, and `vai.learn` draws the border. The
result, the **rule**, is a short text. You store it in a table like any other value: with a name, a backup and access rights.

Eighteen marked sentences are enough for a small demonstration. Here is the rule at work on the tickets:

```sql
SELECT id, vai.matches(vec, rule) AS leaves, ROUND(vai.predict(vec, rule), 2) AS probability, body
FROM tickets CROSS JOIN rules WHERE name = 'wants to leave' ORDER BY probability DESC LIMIT 9;
```
```
 id | leaves | probability |                              body
----+--------+-------------+----------------------------------------------------------------
 19 | t      |        0.86 | أريد إنهاء عقدي والانتقال إلى شركة أخرى
 13 | t      |        0.77 | Please close my account, I have had enough
 14 | t      |        0.76 | Ich kündige meinen Vertrag zum Monatsende
 15 | t      |        0.71 | Your competitor offers the same for half the price, so goodbye
 17 | t      |        0.69 | החלטתי לעבור לחברה אחרת
  5 | t      |        0.66 | I am moving to another provider next month
 18 | t      |        0.53 | החבילה שלי עדיין לא הגיעה
  9 | t      |         0.5 | Je ne peux plus me connecter
  8 | f      |        0.43 | The app says my account is locked
```

The rule saw English sentences only, and all six customers who want to leave are at the top, in four languages. Ticket 16, the one that fooled the first query, contains the
word "cancel" and is not even in this list. But look at tickets 18 and 9: a late parcel and a login problem, and the rule says yes. Its probability gives it away. Both are close to
0.5, which means "I am not sure".

And it is quick, because no model is involved any more: only multiplications and additions. One rule over 100,000 rows took 0.35 seconds.

### Step 3: mark the right examples, not many

Marking is work, so the library helps to spend it well. If you mark random tickets, most of them teach nothing: they are clearly a no. `vai.suggest` looks for the
rows from which the rule learns most, above all those where it is not sure:

```sql
SELECT s.id, s.reason, ROUND(s.score, 2) AS score, t.body
FROM (SELECT vai.suggest(id, vai.predict(vec, rule) USING PARAMETERS n = 4) OVER ()
      FROM tickets CROSS JOIN rules WHERE name = 'wants to leave') s
JOIN tickets t USING (id) ORDER BY s.reason DESC, s.id;
```
```
 id | reason | score |                  body
----+--------+-------+-----------------------------------------
  9 | unsure |   0.5 | Je ne peux plus me connecter
 18 | unsure |  0.53 | החבילה שלי עדיין לא הגיעה
  2 | random |  0.37 | The box was empty when I opened it
 19 | high   |  0.86 | أريد إنهاء عقدي والانتقال إلى شركة أخرى
```

It asks about the login problem and the late parcel: exactly the two tickets that the rule got wrong. A person marks these four rows, `learn` runs again, and the
answer is right:

```sql
SELECT id, region, body FROM tickets WHERE vai.matches(vec, (SELECT rule FROM rules WHERE name = 'wants to leave')) ORDER BY id;
```
```
 id | region |                              body
----+--------+----------------------------------------------------------------
  5 | North  | I am moving to another provider next month
 13 | East   | Please close my account, I have had enough
 14 | South  | Ich kündige meinen Vertrag zum Monatsende
 15 | East   | Your competitor offers the same for half the price, so goodbye
 17 | East   | החלטתי לעבור לחברה אחרת
 19 | North  | أريد إنهاء عقدي والانتقال إلى شركة أخرى
```

All six, and nobody else. That is the whole method: learn, let the rule show its doubts, answer them, learn again.

This made the largest difference in all our tests. With 200 random examples, the mean F1, a common measure from 0 to 100 for how well a yes/no question is answered, was
78. With 200 suggested examples it was 87. And if you do not want to start from nothing, ten ready-made concepts for customer support, in English and Hebrew, choose
the first rows for you.

### Does it work? The test

We compared the method with a strong hosted LLM on ten questions about public customer texts: bank messages, shop chats and consumer complaints. The LLM read every row. Our
side saw the vectors and the marked examples. The ten questions were measured with the same method in Python.

![Mean F1 of ten questions: learn with 50, 200 and 1,000 examples, and a hosted LLM](docs/charts/learn.svg)

With 1,000 marked examples, a small model on a CPU was level with the LLM: 90.4 against 89.8. With 200 examples it was 3 points behind. It also depends on the texts. On short
messages and chats, 200 examples gave 90 against 91. On long complaints they gave 72 against 85. So this is a tool for tickets, chats, reviews and comments, not for contracts.

With categories instead of yes and no, 20 examples per category gave **93% right answers** on average.

### English, Hebrew and Arabic

The first version of the library did not pass our own test. We had allowed ourselves 5 points behind the LLM with 200 examples, and it was 6.7. Then we tested Arabic, and with
20 examples per category only 69% of the answers were right, against 85% in Hebrew. A library that calls itself multilingual should do better.

So we looked for another small model, and chose it on other texts than those of the test. The new one is just as large and almost as fast. But it had a surprise for us: it puts all
texts close together, so that even strangers look alike, and the first rules were unsure of everything. `learn` now measures how close together the examples
lie, and adjusts itself. The results above are from the second run, with the new model. And these are the languages, with the same texts in all three:

| | English | Hebrew | Arabic |
|---|---:|---:|---:|
| Right category, 20 examples each | 91.5% | 87.5% | 88.0% |
| Search, `embed` and `rerank` (nDCG@10, best is 100) | 97.8 | 92.8 | 94.2 |
| A yes/no question, 1,000 examples (F1) | 91.7 | 87.6 | 85.8 |

One weak spot remains: with only 200 examples, the yes/no question in Arabic reached 77. In Arabic, mark more.

### And when there are no examples yet?

Two optional functions use larger models:

- **`classify`** needs only the names of the categories. It chose the right one for 86% of the texts, and in Arabic for 76.5%. It reads every text again, so it is made for a first look or for a few
  hundred rows, not for a whole table.
- **`rerank`** is the second look of a search. `embed` finds the best 20 candidates quickly, `rerank` reads each one together with the question and sorts them again. It takes
  half a second, and lifted the quality of the search most where it was weakest, in Arabic from 84 to 94:

![Quality of the search in English, Hebrew and Arabic, with embed alone and with embed and rerank](docs/charts/rerank.svg)

### What we learned while building it

- **The tokenizer was the hidden half of the work.** Before a model sees a text, the text is cut into pieces, and every piece must be the same as in training. We
  wrote this part new in C++ and compared it with the original 1.2 million times for each of 11 models, on texts in 52 languages and on deliberately damaged ones. The number of differences: zero.
- **Small models are sensitive to company.** With 8-bit weights, a text gets a slightly different vector if other texts are computed in the same call. So the library
  computes one text at a time, and the same text always gives the same vector on the same type of processor.
- **A rule travels well.** With the first model we used one rule on two different types of processor. For 2,000 texts, not one answer changed.

All results, the good and the bad ones, are in [results/RESULTS.md](results/RESULTS.md), and the scripts to repeat them are in the repository.

### When to use something else

For summaries, for writing, for free questions about long documents, an LLM is the right tool. `vai` does one thing: it makes the meaning of many short texts available to
SQL, quickly and again and again. The two work well together. Let SQL find the 200 tickets that matter among a million, and spend the expensive reading on those.

## How to install

### What you need

- Vertica with its C++ SDK, on x86_64. Tested with Vertica 26.4 (one node, Ubuntu, g++ 15) and Vertica 26.3 (Eon Mode, 5 nodes, RHEL 8.10, g++ 8.5).
- On one Vertica node: g++ with C++17, `make`, `curl`, `vsql`, and a database administrator.
- About 350 MB of disk per node with the default model.

### Step by step

Run the commands on one Vertica node. Vertica copies the library and the model to all other nodes. `vsql` takes its settings from the environment (`VSQL_USER`,
`VSQL_PASSWORD`, `VSQL_DATABASE` and so on).

**1. Get the source.**

```
git clone https://github.com/mogomo/vertica-ai-udx.git
cd vertica-ai-udx
```

**2. Download ONNX Runtime and the default model.** Every file is checked against its SHA-256 sum.

```
scripts/get_models.sh
```

**3. Build the library, and test it without Vertica.**

```
make && make test
```

**4. Install it into the schema `vai`, and test it in the database.**

```
make deploy
make test_sql
```

That is all for `embed`, `embed_rows`, `suggest`, `learn`, `matches`, `predict` and `category`. On our workstation, download, build and installation took about one minute.

**5. Add what you need.** Each part is optional:

| Part | Commands | Extra download |
|---|---|---|
| Ready-made concepts | `scripts/install_concepts.sh` | none |
| `vai.rerank` | `scripts/get_models.sh rerank && make rerank && make deploy_rerank` | 270 MB |
| `vai.classify` | `scripts/get_models.sh classify && make classify && make deploy_classify` | 1.1 GB |

Vertica stores the optional models twice on every node.

**6. Try it.** With all parts installed, this runs every example of this page in a schema of its own, `vai_demo`:

```
vsql -f examples/all_functions.sql
```

### Rights for other users

Run this again after you add an optional library:

```sql
GRANT USAGE ON SCHEMA vai TO some_user;
GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA vai TO some_user;
GRANT SELECT ON vai.concept_rules TO some_user;      -- only for the ready-made concepts
```

### Special cases

- **No network on the node?** Run `scripts/get_models.sh --download_only` on another machine, copy the folder `third_party/download` to the node, then run
  `scripts/get_models.sh --from=DIR` there.
- **Another embedding model?** `minilm` is a little faster, and weaker in Hebrew, in Arabic and in search: `scripts/get_models.sh minilm`, then
  `make deploy MODELS=minilm`. Vectors of different models do not fit together: embed your texts and learn your rules again.
- **Several embedding models?** `scripts/get_models.sh e5-small minilm`, then `make deploy MODELS="e5-small minilm"`. Name one in each call:
  `USING PARAMETERS model = 'e5-small'`.

### Remove it

```
make undeploy               # everything: all libraries, the concept rules and the schema. Your tables and vectors stay
make undeploy_rerank        # only vai.rerank
make undeploy_classify      # only vai.classify
```

> **Warning: never remove `vai` with CASCADE.** If a table has a column `DEFAULT vai.embed(...)`, then `DROP LIBRARY ... CASCADE` drops **the whole table with
> its rows**, without a message (seen with Vertica 26.4). `make undeploy` never uses CASCADE: it stops and names the table. Then run
> `ALTER TABLE ... ALTER COLUMN ... DROP DEFAULT`, which keeps the vectors, and repeat.

## All functions

### Which function for which job

| You want to | Use | What it does | Type | Library |
|---|---|---|---|---|
| Search by meaning, compare texts | [`vai.embed`](#vaiembed) | one text to one vector | scalar | base |
| Prepare a whole table | [`vai.embed_rows`](#vaiembed_rows) | many texts to vectors, in parallel | transform | base |
| Know which rows to mark | [`vai.suggest`](#vaisuggest) | picks the rows that teach a rule most | transform | base |
| Teach your own question | [`vai.learn`](#vailearn) | marked examples to a rule | transform | base |
| Filter with a yes/no rule | [`vai.matches`](#vaimatches) | true or false per row | scalar | base |
| Sort with a category rule | [`vai.category`](#vaicategory) | the category of a row | scalar | base |
| Know how sure a rule is | [`vai.predict`](#vaipredict) | a probability from 0 to 1 | scalar | base |
| Sort into categories without examples | [`vai.classify`](#vaiclassify) | one of the categories you name | transform | optional |
| Improve the order of search results | [`vai.rerank`](#vairerank) | how well a text answers a question | transform | optional |
| Start with a ready-made concept | [`vai.concept_rules`](#vaiconcept_rules) | a table with ten rules | table | base, one extra step |

**The usual way through them:** `embed_rows` once per table → `suggest` → you mark the rows → `learn` → `matches` or `category` in every query.
Repeat `suggest`, mark, `learn` until the answers are good enough.

What holds for all functions:

- **Privileges:** `USAGE` on the schema `vai` and `EXECUTE` on the functions, see [Rights for other users](#rights-for-other-users).
- **`id`** can have any simple type, such as INT, VARCHAR or UUID. It comes back unchanged.
- **`vec`** is a vector from `vai.embed` or `vai.embed_rows`. All vectors that meet in one query, table or rule must come from the same model.
- **Texts** can be VARCHAR or LONG VARCHAR, in UTF-8.
- **Transform functions** need an `OVER` clause. Use the one shown in the syntax: it decides how the work is spread.
- **All examples are real.** They come from one run of [examples/all_functions.sql](examples/all_functions.sql) with Vertica 26.4, mistakes included.
  Run the file yourself: `vsql -f examples/all_functions.sql`.

### The data of the examples

Twenty support tickets in English, German, French, Hebrew and Arabic. The column `vec` fills itself:

```sql
CREATE SCHEMA vai_demo;
SET SEARCH_PATH TO vai_demo, public;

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
```

### vai.embed

Turns one text into a vector: 384 numbers that stand for its meaning. Texts with a similar meaning get similar vectors, also across languages.

**Syntax**

```sql
vai.embed( text [ USING PARAMETERS model = 'name', max_tokens = n ] )
```

| Argument, parameter | Default | Meaning |
|---|---|---|
| `text` | | the text |
| `model` | the installed model | name of the model; needed only if several are installed |
| `max_tokens` | the limit of the model, 512 | read at most this many tokens; 512 are about 320 to 400 English words |

**Returns** `ARRAY[FLOAT, 384]`. NULL for a NULL text.

**Use it for** a search text, for new rows as a column `DEFAULT`, and for small sets. For a whole table, `embed_rows` is about 6 times faster.

**Example.** Search for a problem, not for words. The search text is English, the best hit is Arabic, and no hit contains the words "log in":

```sql
SELECT id, ROUND(COSINE_SIMILARITY(vec, vai.embed('I cannot log in to my account')), 2) AS similarity, body
FROM tickets ORDER BY similarity DESC LIMIT 4;
```
```
 id | similarity |                         body
----+------------+-------------------------------------------------------
 20 |       0.95 | لا أستطيع الدخول إلى حسابي
  8 |       0.92 | The app says my account is locked
  9 |       0.91 | Je ne peux plus me connecter
  7 |        0.9 | I forgot my password and the reset mail does not come
```

**Good to know**

- A column `DEFAULT vai.embed(body)` works with INSERT and COPY. An UPDATE of the text does not renew the vector: update the vector column too.
- **Compare similarities with each other, not with a fixed limit.** The default model puts all texts close together: here even unrelated ones reach about 0.8. The order is
  what counts. For a yes or no, use `vai.learn`.
- Longer texts are cut after `max_tokens`. The rest does not count. A smaller number makes long texts faster.
- Another type of processor gives slightly different numbers. Search and rules work across them, but never compare vectors for equality.

### vai.embed_rows

The same vectors as `vai.embed`, for many rows. Vertica runs several instances of it on every node.

**Syntax**

```sql
vai.embed_rows( id, text [ USING PARAMETERS model = 'name', max_tokens = n ] ) OVER ( PARTITION BEST )
```

| Argument, parameter | Default | Meaning |
|---|---|---|
| `id` | | the key of the row |
| `text` | | the text |
| `model`, `max_tokens` | as for `vai.embed` | as for `vai.embed` |

**Returns** one row per input row: `id`, `vec ARRAY[FLOAT, 384]`. `vec` is NULL for a NULL text.

**Use it for** the first load of a table and for every large batch.

**Example.** Two new tickets in a table without vectors:

```sql
CREATE TABLE new_tickets (id INT, body VARCHAR(4000));
INSERT INTO new_tickets SELECT 101, 'The courier left my parcel in the rain' UNION ALL SELECT 102, 'I want to stop my subscription';

CREATE TABLE ticket_vec AS SELECT vai.embed_rows(id, body) OVER (PARTITION BEST) FROM new_tickets;

SELECT id, ARRAY_LENGTH(vec) AS dimensions, ROUND(vec[0], 3) AS first_number, ROUND(vec[1], 3) AS second_number FROM ticket_vec ORDER BY id;
```
```
 id  | dimensions | first_number | second_number
-----+------------+--------------+---------------
 101 |        384 |         0.02 |         0.002
 102 |        384 |        0.029 |         0.009
```

### vai.suggest

Says which rows a person should mark next, so that a few marks teach as much as possible. For yes/no questions.

**Syntax**

```sql
vai.suggest( id, score [ USING PARAMETERS n = 10, first = false, seed = 1 ] ) OVER ()
```

| Argument, parameter | Default | Meaning |
|---|---|---|
| `id` | | the key of the row |
| `score` | | FLOAT. First round: a similarity to your question. Later rounds: the probability from `vai.predict` |
| `n` | 10 | how many rows to choose, 1 to 1,000 |
| `first` | false | true for the first round, when there is no rule yet |
| `seed` | 1 | another number gives other random rows |

**Returns** `id`, `reason`, `score`. The reasons:

- `high`: the highest scores.
- `random`: a random choice, so that nothing is overlooked.
- `unsure`: close to 0.5, where the rule does not know. Only in later rounds.

**Use it for** choosing the rows to mark. In our test, 200 well-chosen examples gave a mean F1 of 87, 200 random ones 78.

**Example, first round.** There is no rule yet, so an English sentence describes the question. The three rows with the reason `high` are
customers who want to leave, in Arabic, English and German:

```sql
SELECT s.id, s.reason, ROUND(s.score, 2) AS score, t.body
FROM (SELECT vai.suggest(id, COSINE_SIMILARITY(vec, vai.embed('I want to leave and cancel my contract'))
             USING PARAMETERS n = 6, first = true) OVER () FROM tickets) s
JOIN tickets t USING (id) ORDER BY s.reason, s.score DESC;
```
```
 id | reason | score |                    body
----+--------+-------+--------------------------------------------
 19 | high   |  0.92 | أريد إنهاء عقدي والانتقال إلى شركة أخرى
 13 | high   |   0.9 | Please close my account, I have had enough
 14 | high   |  0.89 | Ich kündige meinen Vertrag zum Monatsende
  2 | random |  0.85 | The box was empty when I opened it
  4 | random |  0.84 | You charged my card twice for one order
 12 | random |  0.83 | Why is there an extra fee on my invoice?
```

**Example, next round.** Now with the rule from [`vai.learn`](#vailearn) below. It asks about tickets 9 and 18, exactly the two that the rule gets
wrong, see [`vai.predict`](#vaipredict):

```sql
SELECT s.id, s.reason, ROUND(s.score, 2) AS score, t.body
FROM (SELECT vai.suggest(id, vai.predict(vec, rule) USING PARAMETERS n = 4) OVER ()
      FROM tickets CROSS JOIN rules WHERE name = 'wants to leave') s
JOIN tickets t USING (id) ORDER BY s.reason DESC, s.id;
```
```
 id | reason | score |                  body
----+--------+-------+-----------------------------------------
  9 | unsure |   0.5 | Je ne peux plus me connecter
 18 | unsure |  0.53 | החבילה שלי עדיין לא הגיעה
  2 | random |  0.37 | The box was empty when I opened it
 19 | high   |  0.86 | أريد إنهاء عقدي والانتقال إلى شركة أخرى
```

**Good to know**

- Leave out the rows that are already marked: `WHERE id NOT IN (SELECT id FROM my_marks)`.
- 20 rows for the first round and 10 for each later one worked well.

### vai.learn

Learns a rule from marked examples. The type of the label decides what kind of rule: BOOLEAN for a yes/no question, VARCHAR for categories.

**Syntax**

```sql
vai.learn( vec, label [ USING PARAMETERS model = 'name' ] ) OVER ( [ PARTITION BY ... ] )
```

| Argument, parameter | Default | Meaning |
|---|---|---|
| `vec` | | the vector of the example |
| `label` | | BOOLEAN: does the example belong to the question? VARCHAR: the name of its category, at most 128 bytes |
| `model` | empty | name of the model that made the vectors. It is only written into the rule, as a note for you |

**Returns** one row per partition:

| Label | Columns |
|---|---|
| BOOLEAN | `rule VARCHAR(65000)`, `examples`, `positives`, `cv_f1` |
| VARCHAR | `rule VARCHAR(65000)`, `examples`, `categories`, `cv_accuracy` |

`cv_f1` and `cv_accuracy` come from a cross-validation on your examples, from 0 to 1. They are a guide, and a rough one with few examples.

**Use it for** every question that you ask again and again. A rule is a text: keep it in a table, where it is versioned, backed up and granted like any other row.

**Example, yes or no.** Who wants to leave? Eighteen marked sentences:

```sql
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
```
```
 examples | positives | cv_f1 |                       rule_starts_with
----------+-----------+-------+--------------------------------------------------------------
       18 |         8 |  0.94 | vai-rule 1 model=- dimensions=384 threshold=0.5 bias=-1.3676
```

**Example, categories.** Five sentences for each of four topics. The rule goes into the same table:

```sql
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
```
```
 examples | categories | cv_accuracy
----------+------------+-------------
       20 |          4 |         0.9
```

**Good to know**

- **How many examples?** Yes/no: 200 is a good start, 1,000 for difficult questions. Categories: 20 each. The examples here are tiny so that you can read them.
- At most 31 categories in one rule.
- Rows with a NULL vector or a NULL label do not count. A yes/no rule needs examples of both answers.
- Numbers as labels need `::VARCHAR`.
- `OVER (PARTITION BY question)` learns one rule per question in one statement.

### vai.matches

Applies a yes/no rule: does this row belong to the question?

**Syntax**

```sql
vai.matches( vec, rule )
```

| Argument | Meaning |
|---|---|
| `vec` | the vector of the row |
| `rule` | a yes/no rule from `vai.learn` |

**Returns** `BOOLEAN`: true if the probability reaches the threshold in the rule, 0.5. NULL if an argument is NULL.

**Use it for** `WHERE`, `CASE` and `GROUP BY`. 100,000 rows took 0.35 seconds.

**Example.** A person has marked the four tickets that [`vai.suggest`](#vaisuggest) asked about. Learn again, now from 22 examples:

```sql
INSERT INTO marks (body, leaves, vec) SELECT body, id = 19, vec FROM tickets WHERE id IN (2, 9, 18, 19);
UPDATE rules SET rule = (SELECT rule FROM (SELECT vai.learn(vec, leaves) OVER () FROM marks) r) WHERE name = 'wants to leave';
COMMIT;
```

How many customers may leave, by region? A question about meaning becomes ordinary SQL:

```sql
SELECT region, COUNT(*) AS tickets_at_risk
FROM tickets WHERE vai.matches(vec, (SELECT rule FROM rules WHERE name = 'wants to leave')) GROUP BY region ORDER BY region;
```
```
 region | tickets_at_risk
--------+-----------------
 East   |               3
 North  |               2
 South  |               1
```

And who are they?

```sql
SELECT id, region, body FROM tickets WHERE vai.matches(vec, (SELECT rule FROM rules WHERE name = 'wants to leave')) ORDER BY id;
```
```
 id | region |                              body
----+--------+----------------------------------------------------------------
  5 | North  | I am moving to another provider next month
 13 | East   | Please close my account, I have had enough
 14 | South  | Ich kündige meinen Vertrag zum Monatsende
 15 | East   | Your competitor offers the same for half the price, so goodbye
 17 | East   | החלטתי לעבור לחברה אחרת
 19 | North  | أريد إنهاء عقدي والانتقال إلى شركة أخرى
```

All six customers who want to leave, in four languages, and nobody else. Four of the tickets are among the examples now. Ticket 19 is one of them, but the first rule had
already found it, see [`vai.predict`](#vaipredict).

### vai.predict

Says how sure a rule is.

**Syntax**

```sql
vai.predict( vec, rule )
```

| Argument | Meaning |
|---|---|
| `vec` | the vector of the row |
| `rule` | any rule from `vai.learn` |

**Returns** `FLOAT` from 0 to 1. With a yes/no rule: the probability of yes. With a category rule: the probability of the category that `vai.category` chooses.
NULL if an argument is NULL.

**Use it for** sorting by certainty, for a threshold of your own, and as the score for [`vai.suggest`](#vaisuggest).

**Example.** The nine tickets with the highest probability, with the first rule. It learned from 18 English sentences only, and all six customers who want to leave are at
the top, in four languages. Tickets 18 and 9 are wrong, a late parcel and a login problem. Their probability is close to 0.5, so the rule is not sure of them:

```sql
SELECT id, vai.matches(vec, rule) AS leaves, ROUND(vai.predict(vec, rule), 2) AS probability, body
FROM tickets CROSS JOIN rules WHERE name = 'wants to leave' ORDER BY probability DESC LIMIT 9;
```
```
 id | leaves | probability |                              body
----+--------+-------------+----------------------------------------------------------------
 19 | t      |        0.86 | أريد إنهاء عقدي والانتقال إلى شركة أخرى
 13 | t      |        0.77 | Please close my account, I have had enough
 14 | t      |        0.76 | Ich kündige meinen Vertrag zum Monatsende
 15 | t      |        0.71 | Your competitor offers the same for half the price, so goodbye
 17 | t      |        0.69 | החלטתי לעבור לחברה אחרת
  5 | t      |        0.66 | I am moving to another provider next month
 18 | t      |        0.53 | החבילה שלי עדיין לא הגיעה
  9 | t      |         0.5 | Je ne peux plus me connecter
  8 | f      |        0.43 | The app says my account is locked
```

### vai.category

Applies a category rule: which category fits best?

**Syntax**

```sql
vai.category( vec, rule )
```

| Argument | Meaning |
|---|---|
| `vec` | the vector of the row |
| `rule` | a rule with categories from `vai.learn` |

**Returns** `VARCHAR(128)`, the name of the most probable category. NULL if an argument is NULL.

**Use it for** sorting many rows into your own categories. 100,000 rows took 1.0 second with 10 categories.

**Example.** The topic of every ticket, with the probability next to it:

```sql
SELECT id, vai.category(vec, rule) AS topic, ROUND(vai.predict(vec, rule), 2) AS probability, body
FROM tickets CROSS JOIN rules WHERE name = 'topic' ORDER BY id;
```
```
 id |  topic   | probability |                              body
----+----------+-------------+----------------------------------------------------------------
  1 | delivery |        0.72 | My parcel never arrived
  2 | delivery |        0.46 | The box was empty when I opened it
  3 | delivery |         0.5 | Mein Paket ist seit zwei Wochen verschwunden
  4 | billing  |        0.61 | You charged my card twice for one order
  5 | leaving  |        0.59 | I am moving to another provider next month
  6 | billing  |        0.48 | La facture de ce mois est fausse
  7 | login    |        0.58 | I forgot my password and the reset mail does not come
  8 | login    |        0.77 | The app says my account is locked
  9 | leaving  |        0.46 | Je ne peux plus me connecter
 10 | billing  |        0.31 | Thank you, the technician was great
 11 | delivery |        0.47 | Where is my order? It should have been here on Monday
 12 | billing  |        0.87 | Why is there an extra fee on my invoice?
 13 | leaving  |        0.59 | Please close my account, I have had enough
 14 | leaving  |        0.59 | Ich kündige meinen Vertrag zum Monatsende
 15 | leaving  |        0.46 | Your competitor offers the same for half the price, so goodbye
 16 | leaving  |         0.4 | How do I cancel one item in my order?
 17 | leaving  |         0.7 | החלטתי לעבור לחברה אחרת
 18 | billing  |        0.36 | החבילה שלי עדיין לא הגיעה
 19 | leaving  |        0.85 | أريد إنهاء عقدي والانتقال إلى شركة أخرى
 20 | login    |        0.73 | لا أستطيع الدخول إلى حسابي
```

Read it with the probability. All 12 answers that show 0.5 or more are right. Tickets 9 and 18 are wrong, and both are below 0.5. More examples are the cure: with 20 per
category instead of 5, 93% were right in our tests.

**Good to know**

- Every row gets a category, also one that fits none, such as tickets 10 and 16. Treat answers below 0.5 as "unknown":
  `CASE WHEN vai.predict(vec, rule) >= 0.5 THEN vai.category(vec, rule) END`.
- The probabilities grow with the number of examples. With 5 per category, about half of the texts reached 0.5 in our test. With 20 per category it was 82%, and
  97.5% of those answers were right.

### vai.classify

Chooses one of the categories that you name in the query, without any examples. An optional library with a larger model.

**Syntax**

```sql
vai.classify( id, text USING PARAMETERS categories = 'a|b|c' [, max_tokens = 512 ] ) OVER ( PARTITION BY MOD(HASH(id), 16) )
```

| Argument, parameter | Default | Meaning |
|---|---|---|
| `id` | | the key of the row |
| `text` | | the text itself, not a vector |
| `categories` | | the names of the categories, separated by `\|`. Clear names help: "delivery problem" rather than "logistics" |
| `max_tokens` | 512 | limit for categories and text together, at most 1,024. A smaller number is faster |

**Returns** one row per input row: `id`, `category`, `probability`. NULL for an empty text.

**Use it for** a first look at new data, or for a few hundred rows after a filter.

**Example.** The same tickets, with no example at all:

```sql
SELECT c.id, c.category, ROUND(c.probability, 2) AS probability, t.body
FROM (SELECT vai.classify(id, body USING PARAMETERS categories = 'delivery problem|invoice or payment|login problem|customer wants to leave')
             OVER (PARTITION BY MOD(HASH(id), 16)) FROM tickets) c
JOIN tickets t USING (id) ORDER BY c.id;
```
```
 id |        category         | probability |                              body
----+-------------------------+-------------+----------------------------------------------------------------
  1 | delivery problem        |           1 | My parcel never arrived
  2 | login problem           |         0.9 | The box was empty when I opened it
  3 | delivery problem        |        0.99 | Mein Paket ist seit zwei Wochen verschwunden
  4 | invoice or payment      |        0.89 | You charged my card twice for one order
  5 | customer wants to leave |           1 | I am moving to another provider next month
  6 | invoice or payment      |           1 | La facture de ce mois est fausse
  7 | login problem           |        0.87 | I forgot my password and the reset mail does not come
  8 | login problem           |           1 | The app says my account is locked
  9 | login problem           |           1 | Je ne peux plus me connecter
 10 | invoice or payment      |        0.69 | Thank you, the technician was great
 11 | delivery problem        |        0.91 | Where is my order? It should have been here on Monday
 12 | invoice or payment      |           1 | Why is there an extra fee on my invoice?
 13 | customer wants to leave |           1 | Please close my account, I have had enough
 14 | customer wants to leave |           1 | Ich kündige meinen Vertrag zum Monatsende
 15 | customer wants to leave |        0.86 | Your competitor offers the same for half the price, so goodbye
 16 | customer wants to leave |        0.87 | How do I cancel one item in my order?
 17 | customer wants to leave |           1 | החלטתי לעבור לחברה אחרת
 18 | delivery problem        |           1 | החבילה שלי עדיין לא הגיעה
 19 | customer wants to leave |           1 | أريد إنهاء عقدي والانتقال إلى شركة أخرى
 20 | login problem           |           1 | لا أستطيع الدخول إلى حسابي
```

Of the 18 tickets that fit a category, 17 are right, in five languages. The empty box (2) is wrong. Tickets 10 and 16 fit no category and get one anyway.

**Good to know**

- It is for choosing between categories, not for yes/no questions or negation.
- It reads every text with a large model: 200 short texts took 5 to 9 seconds. For large tables use `vai.learn` and `vai.category`.
- The authors of the model name English, French, German, Italian, Portuguese and Spanish. We also tested
  Hebrew, 84% right, and Arabic, 76.5% right. For Arabic, `vai.learn` with 20 examples per category is the better choice: 88%.
- If many texts fit no category, use `vai.learn` with a limit of 0.5: the probability of `vai.classify` hardly shows them.

### vai.rerank

Reads a question and a text together and says how well the text answers the question. An optional library.

**Syntax**

```sql
vai.rerank( id, query, passage [ USING PARAMETERS max_tokens = 512 ] ) OVER ( PARTITION BY MOD(HASH(id), 16) )
```

| Argument, parameter | Default | Meaning |
|---|---|---|
| `id` | | the key of the row |
| `query` | | the question |
| `passage` | | the text that may answer it |
| `max_tokens` | 512 | limit for question and text together, at most 1,024 |

**Returns** one row per input row: `id`, `score` from 0 to 1, higher is better. NULL if one of the texts is empty.

**Use it for** the last step of a search: `vai.embed` finds the best 20 rows quickly, `vai.rerank` puts them into a better order.

**Example.** Eight help articles, one question:

```sql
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
```
```
 place | place_before | score |                                   article
-------+--------------+-------+-----------------------------------------------------------------------------
     1 |            1 | 0.509 | To ask for a refund, open the order and choose Return an item. You need the
     2 |            3 | 0.179 | Delivery takes two to four working days. You get a message with a link to f
     3 |            6 | 0.102 | Refunds are paid to the card you used. The money is usually there five work
     4 |            5 | 0.098 | You can change the delivery address until the parcel leaves our warehouse.
     5 |            4 | 0.042 | Items on sale can be exchanged but not refunded.
     6 |            2 | 0.019 | To close your account, write to us from the address you signed up with.
```

The best article stays first. The one about closing an account was second by similarity, and is now last. The one about refunds moves up from 6 to 3.

**Good to know**

- 20 rows took about 0.5 seconds (0.8 for the first call of a session), 100 rows 2 to 3 seconds. Use it for the best results of a search, not for a table.
- Use this `OVER` clause: with `PARTITION BEST` the same 20 rows took 2.2 seconds.
- `score` gives the order within one search. It is not a probability.

### vai.concept_rules

A table with ten ready-made rules for customer support, in English and Hebrew. `scripts/install_concepts.sh` fills it: it embeds the example sentences in
[pack/](pack/README.md) and calls `vai.learn`.

**Columns:** `concept`, `version`, `model`, `rule`. Use `rule` like a yes/no rule of your own.

**Use it for** a better first round of `vai.suggest`. The rules are a starting point, not finished filters: your own marks decide what a question means.
With 50 marked examples, the mean F1 rose from 68 to 79 when a concept chose the first rows. With 200 there was no difference.

**Example.** What is there, and which tickets should be marked first for the question "who wants to leave?":

```sql
SELECT concept, version, model FROM vai.concept_rules ORDER BY concept;
```
```
        concept         | version |  model
------------------------+---------+----------
 account_access_problem | 0.2.0   | e5-small
 churn_threat           | 0.1.0   | e5-small
 delivery_problem       | 0.1.0   | e5-small
 legal_threat           | 0.3.0   | e5-small
 payment_complaint      | 0.2.0   | e5-small
 praise                 | 0.1.0   | e5-small
 product_defect         | 0.2.0   | e5-small
 refund_request         | 0.2.0   | e5-small
 request_for_human      | 0.1.0   | e5-small
 urgent_request         | 0.3.0   | e5-small
```
```sql
SELECT s.id, s.reason, ROUND(s.score, 2) AS score, t.body
FROM (SELECT vai.suggest(id, vai.predict(vec, rule) USING PARAMETERS n = 6, first = true) OVER ()
      FROM tickets CROSS JOIN vai.concept_rules WHERE concept = 'churn_threat' AND model = 'e5-small') s
JOIN tickets t USING (id) ORDER BY s.reason, s.score DESC;
```
```
 id | reason | score |                    body
----+--------+-------+--------------------------------------------
  5 | high   |  0.88 | I am moving to another provider next month
 17 | high   |  0.88 | החלטתי לעבור לחברה אחרת
 19 | high   |  0.79 | أريد إنهاء عقدي والانتقال إلى شركة أخرى
 12 | random |  0.71 | Why is there an extra fee on my invoice?
  4 | random |  0.09 | You charged my card twice for one order
  2 | random |  0.07 | The box was empty when I opened it
```

All three rows with the reason `high` are customers who want to leave. The pack has no Arabic examples, and the Arabic ticket is among them.

## Try it

The repository is [github.com/mogomo/vertica-ai-udx](https://github.com/mogomo/vertica-ai-udx), under the MIT License. A good first hour: install it, embed one table of your
own, ask `suggest` for 20 rows, mark them, and look at what the first rule finds.

## Disclaimer

This work is provided "as is", without warranty of any kind, express or implied. It is a personal demonstration: a use case of what a Vertica UDx can do.
It is not part of Rocket Software's Vertica offering and is not supported by Rocket Software. All product names, trademarks and brands mentioned here
belong to their respective owners and are used for identification and reference only.
