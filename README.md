# vertica-ai-udx: AI functions in SQL for Vertica, no LLM needed

**Contents:** [What is it](#what-is-it) · [The need](#the-need) · [The answer](#the-answer) · [Test results](#test-results) ·
[How to install](#how-to-install) · [What is included](#what-is-included) · [All functions](#all-functions) · [Disclaimer](#disclaimer)

## What is it

`vai` is a C++ library of functions for Vertica that lets a SQL query understand text: search by meaning, learn a question from a few examples, sort texts into
categories, and put the best search results first.

Small open models run **inside Vertica, on the CPU**. There is no LLM server to run, no GPU, no Python and no fee per call, and no text leaves the database.

**Tested in English, Hebrew and Arabic**, see [the results](#english-hebrew-and-arabic). The authors of the default model name about 100 languages.

[![The film: Who Wants to Leave? Teaching Vertica to Understand Text. Calls and emails around a black database with a graduation cap; example of a phone company use case](docs/video.jpg)](https://youtu.be/UjNe0S2NlgE)

**▶ [Who Wants to Leave? Teaching Vertica to Understand Text, in SQL](https://youtu.be/UjNe0S2NlgE)** (YouTube, 10 minutes).
The whole way with twenty tickets, step by step: install, load, teach, improve, ask.

```sql
SELECT region, COUNT(*) AS tickets_at_risk
FROM tickets
WHERE vai.matches(vec, (SELECT rule FROM rules WHERE name = 'wants to leave'))
GROUP BY region ORDER BY region;
```
```
 region | tickets_at_risk
--------+-----------------
 East   |               3
 North  |               2
 South  |               1
```

*How many customers may leave, by region? The rule `wants to leave` was learned from 22 marked sentences, 19 of them English. It finds the customers who wrote in German,
Hebrew and Arabic too.*

## The need

**A database finds, counts and joins text. It does not understand it.** Among twenty support tickets, six come from customers who want to leave. The classic
search finds none of them. It finds somebody who wants to change an order:

```sql
SELECT id, body FROM tickets WHERE body ILIKE '%cancel%';
```
```
 id |                 body
----+---------------------------------------
 16 | How do I cancel one item in my order?
```

The six who leave write "I am moving to another provider next month" or "Ich kündige meinen Vertrag zum Monatsende", and two of them write in Hebrew and in Arabic.

**A large language model understands more, but it reads every row again for every question.** A local 26B model needed about half a second per short message on our
workstation. For 100,000 messages, one after another, that is about 12 hours, for one question. A hosted model is a contract, a bill, and a copy of your customers'
texts outside the database.

**And only you know what the question means.** Is "can I cancel one item?" a cancellation? Does "I was charged twice" ask for a refund? Such borders belong to your business.

## The answer

<p align="center"><img src="docs/how_it_works.png" width="560" alt="How it works in three steps. Load: a small model reads every ticket and stores its meaning, and similar meanings get similar colors. Teach: marked examples, yes or no, become one learned rule, wants_to_leave. Ask: WHERE vai.matches(ticket_meaning, wants_to_leave) finds the two tickets from subscribers who want to leave."></p>

*The whole idea in one picture: load, teach, ask. In the examples below, `ticket_text` is the column `body`, `ticket_meaning` is the column `vec`, and
`wants_to_leave` is the column `rule`.*

**Embed once, then ask as often as you like.** A small model turns each text into a vector, 384 numbers that stand for its meaning, and Vertica stores it next to the
row. This is the only slow computation, and it happens once per text. After that, a new question needs some marked examples and a fraction of a second.

| The need | The answer in this repository |
|---|---|
| Find texts by meaning, in English, Hebrew, Arabic and many other languages | `embed`, `embed_rows` |
| Teach the database your own question | `learn`: mark examples, get a rule |
| Mark as few examples as possible | `suggest` picks the rows worth marking, ready-made concepts give a head start |
| Use the question in every report | `matches`, `category`, `predict` in ordinary SQL |
| Sort new data without any examples | `classify` |
| Put the best search result on top | `rerank` |
| Keep the data where it is | everything runs in Vertica, in a process of its own (fenced) |

An LLM remains the right tool for summaries, for writing text, and for long documents.

## Test results

All numbers, with their conditions and raw data: [results/RESULTS.md](results/RESULTS.md). Quality was measured on public data sets, speed on one workstation (Intel
Core Ultra 7 165H, 22 threads, Vertica 26.4 on one node).

### Speed

| What | Measured |
|---|---:|
| `embed_rows`, short texts of about 55 bytes | 1,728 texts per second |
| `embed_rows`, texts of about 560 bytes | 143 texts per second |
| `embed`, one search text | 23 ms |
| `learn`, 200 examples | 0.07 s |
| `matches` on 100,000 rows | 0.35 s |
| `category` on 100,000 rows, 10 categories | 1.0 s |
| `suggest` over 100,000 rows | 0.47 s |
| `rerank`, 20 rows | 0.5 s |
| `classify`, 200 short texts | 5 to 9 s |

One million short texts are embedded in about 10 minutes (calculated).

### Yes/no questions: `learn` against an LLM that reads every row

![Mean F1 of ten questions: learn with 50, 200 and 1,000 examples, and a hosted LLM](docs/charts/learn.svg)

| Ten questions on bank messages, shop chats and consumer complaints | Mean F1 |
|---|---:|
| `learn`, 1,000 examples | **90.4** |
| `learn`, 200 examples | 86.7 |
| `learn`, 50 examples | 76.0 |
| Claude Opus 5.6, no examples, reads every row | 89.8 |

- **With 1,000 examples `learn` is level with the LLM**, with 200 it is 3.1 points behind (95% interval 0.9 to 5.3).
- **Short messages and chats are the strength:** 90.2 with 200 examples, the LLM 91.1.
- **Long complaints are not:** 72.4 with 200 examples and 77.7 with 1,000, the LLM 84.7.
- On two questions `learn` was much better than the LLM, because it learned how the people who labelled the data draw the border. Without these two it is 7.3 points behind
  with 200 examples, and 3.3 with 1,000.
- **This is the second run on these questions.** Before the first one we allowed a gap of 5 points with 200 examples. The first default model, `minilm`, missed it with 6.7. We then
  changed the default model and adjusted `learn` to it. Both choices were made on other data.
- The ten questions were measured with the same method in Python. With `minilm` we repeated one of them with the SQL functions: 82.8 and 83.3 in SQL, 83.7 in Python.

### Categories

![Percent right in five sets of texts: learn with 20 examples per category, and classify without examples](docs/charts/categories.svg)

Mean of the five sets: `learn` with 20 examples per category **92.6%**, `classify` without examples **85.8%**.

### Search

![Quality of the search in English, Hebrew and Arabic, with embed alone and with embed and rerank](docs/charts/rerank.svg)

### English, Hebrew and Arabic

The same texts in all three languages:

| | English | Hebrew | Arabic |
|---|---:|---:|---:|
| Search, `embed` (nDCG@10) | 96.3 | 87.1 | 83.7 |
| Search, `embed`, then `rerank` of the best 20 | **97.8** | **92.8** | **94.2** |
| Categories, `learn` with 20 examples each (percent right) | **91.5** | **87.5** | **88.0** |
| Categories, `classify` without examples (percent right) | 87.5 | 84.0 | 76.5 |
| A yes/no question, `learn` with 200 examples (F1) | 88.5 | 82.4 | 76.7 |
| The same question, 1,000 examples | **91.7** | **87.6** | **85.8** |

- Search and categories were measured in SQL, the yes/no question with the same method in Python. The search texts are in standard Arabic, the others in everyday Arabic from Saudi Arabia.
- **In Arabic, mark more examples for a yes/no question.** We allowed 5 points below Hebrew. With 200 examples it was 5.7, with 1,000 it was 1.8.
- In Arabic, prefer `learn` to `classify`.
- The ready-made concepts have examples in English and Hebrew only.

### The same results as the originals

- The tokenizer, written new in C++, gave the same tokens as the Hugging Face library in 1.2 million comparisons for each of 11 models.
- `embed` gives the same vectors as the Python original on the same type of processor.
- `learn` gives the same probabilities as scikit-learn, to 0.0000003.

### Limits to know

- **Long texts:** only the start is read, about 320 to 400 English words. Split them, or use an LLM.
- **One text at a time:** no summaries, no free questions, no extraction of names or dates.
- **Your texts differ from public data.** Keep some marked rows aside and check your rule on them.
- **Not tested yet:** aarch64, many long texts at the same time, nodes added after the installation, backup and restore of a database with the library.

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

## What is included

| Part | What it is |
|---|---|
| [src/](src/) | the three libraries in C++17: the engine, the tokenizer and the Vertica functions |
| [sql/](sql/), [scripts/](scripts/), [Makefile](Makefile) | download, build, installation, removal |
| [examples/all_functions.sql](examples/all_functions.sql) | every example of this page, ready to run |
| [pack/](pack/README.md) | ten customer support concepts as example sentences in English and Hebrew: refund request, legal threat, delivery problem and others |
| [tests/](tests/) | tests of the engine and of the functions in the database |
| [bench/](bench/), [quality/](quality/), [results/](results/RESULTS.md) | the measurements: scripts, raw data and all results |
| [docs/](docs/) | [design](docs/design.md), [what we found out about Vertica UDx](docs/VERTICA_NOTES.md), [tokenizer](docs/tokenizer.md) |
| [BLOG.md](BLOG.md) | the story behind it |

**Models.** `scripts/get_models.sh` downloads them; they are not in the repository.

| Model | For | Size | License |
|---|---|---:|---|
| multilingual-e5-small, 8 bit (`e5-small`) | `embed`, `embed_rows` | 118 MB | MIT |
| paraphrase-multilingual-MiniLM-L12-v2, 8 bit (`minilm`) | the same, a faster alternative (optional) | 118 MB | Apache 2.0 |
| multilingual-reranker-small, 8 bit | `rerank` (optional) | 268 MB | Apache 2.0 |
| gliner2-multi-v1 | `classify` (optional) | 1.1 GB | Apache 2.0 |

**License.** The source code is under the [MIT License](LICENSE). The models and ONNX Runtime have licenses of their own, see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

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
FROM tickets
WHERE vai.matches(vec, (SELECT rule FROM rules WHERE name = 'wants to leave'))
GROUP BY region ORDER BY region;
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

## Disclaimer

This work is provided "as is", without warranty of any kind, express or implied. It is a personal demonstration: a use case of what a Vertica UDx can do.
It is not part of Rocket Software's Vertica offering and is not supported by Rocket Software. All product names, trademarks and brands mentioned here
belong to their respective owners and are used for identification and reference only.
