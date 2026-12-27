# vertica-ai-udx: AI functions in SQL for Vertica, no LLM needed

**Contents:** [What is it](#what-is-it) · [The need](#the-need) · [The answer](#the-answer) · [Test results](#test-results) ·
[How to install](#how-to-install) · [What is included](#what-is-included) · [All functions](#all-functions) · [Disclaimer](#disclaimer)

## What is it

`vai` is a C++ library of functions for Vertica that lets a SQL query understand text: search by meaning, learn a question from a few examples, sort texts into
categories, and put the best search results first.

Small open models run **inside Vertica, on the CPU**. There is no LLM server to run, no GPU, no Python and no fee per call, and no text leaves the database.

```sql
SELECT region, COUNT(*) AS tickets_at_risk
FROM tickets WHERE vai.matches(vec, (SELECT rule FROM rules WHERE name = 'wants to leave')) GROUP BY region ORDER BY region;
```
```
 region | tickets_at_risk
--------+-----------------
 East   |               2
 North  |               1
 South  |               1
```

*How many customers may leave, by region? The rule `wants to leave` was learned from 18 marked English sentences. It finds the German ticket too.*

## The need

**A database finds, counts and joins text. It does not understand it.** Among sixteen support tickets, four come from customers who want to leave. The classic
search finds none of them. It finds somebody who wants to change an order:

```sql
SELECT id, body FROM tickets WHERE body ILIKE '%cancel%';
```
```
 id |                 body
----+---------------------------------------
 16 | How do I cancel one item in my order?
```

The four who leave write "I am moving to another provider next month" or "Ich kündige meinen Vertrag zum Monatsende".

**A large language model understands more, but it reads every row again for every question.** A local 26B model needed about half a second per short message on our
workstation. For 100,000 messages, one after another, that is about 12 hours, for one question. A hosted model is a contract, a bill, and a copy of your customers'
texts outside the database.

**And only you know what the question means.** Is "can I cancel one item?" a cancellation? Does "I was charged twice" ask for a refund? Such borders belong to your business.

## The answer

**Embed once, then ask as often as you like.** A small model turns each text into a vector, 384 numbers that stand for its meaning, and Vertica stores it next to the
row. This is the only slow computation, and it happens once per text. After that, a new question needs some marked examples and a fraction of a second.

| The need | The answer in this repository |
|---|---|
| Find texts by meaning, in any of 50+ languages | `embed`, `embed_rows` |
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
| `embed_rows`, short texts of about 60 bytes | 1,951 texts per second |
| `embed`, one search text | 11 ms |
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
| `learn`, 1,000 examples | **88.3** |
| `learn`, 200 examples | 83.1 |
| `learn`, 50 examples | 70.2 |
| Claude Opus 5.6, no examples, reads every row | 89.8 |

- **Short messages and chats are the strength:** with 200 examples, 3.5 points behind the LLM.
- **Long complaints are not:** about 20 points behind. The default model reads the first 80 to 100 words.
- **Our own limit was missed.** Before the test we allowed a gap of 5 points with 200 examples. It was 6.7 (95% interval 4.7 to 8.9). The run with 1,000 examples came later.
- On two questions `learn` was better than the LLM, because it learned how the people who labelled the data draw the border. Without these two the gap is about 11.
- The ten questions were measured with the same method in Python. For one question we repeated everything with the SQL functions: 82.8 and 83.3 in SQL, 83.7 in Python.
- On the same messages, Hebrew reached 77.9 and English 87.8.

### Categories

![Percent right in four sets of texts: learn with 20 examples per category, and classify without examples](docs/charts/categories.svg)

| 200 texts from each set, 8 or 10 categories | Bank messages | Shop chats | Voice commands, English | Voice commands, Hebrew | Mean |
|---|---:|---:|---:|---:|---:|
| `learn`, 20 examples per category | 97.5 | 97.5 | 93.5 | 84.5 | **93.3** |
| `classify`, no examples | 91.0 | 90.0 | 87.5 | 84.0 | **88.1** |

### Search

![Quality of the search in English and Hebrew, with embed alone and with embed and rerank](docs/charts/rerank.svg)

| nDCG@10, 488 passages, 150 questions per language | English | Hebrew |
|---|---:|---:|
| `embed` | 84.7 | 66.2 |
| `embed`, then `rerank` of the best 20 | **96.3** | **82.1** |

### The same results as the originals

- The tokenizer, written new in C++, gave the same tokens as the Hugging Face library in 1.2 million comparisons for each of 11 models.
- `embed` gives the same vectors as the Python original on the same type of processor.
- `learn` gives the same probabilities as scikit-learn, to 0.0000003.

### Limits to know

- **Long texts:** only the start is read. Split them, or use an LLM.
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
- **Several embedding models?** `scripts/get_models.sh minilm e5-small`, then `make deploy MODELS="minilm e5-small"`. Name one in each call:
  `USING PARAMETERS model = 'minilm'`.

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
| paraphrase-multilingual-MiniLM-L12-v2, 8 bit | `embed`, `embed_rows` | 118 MB | Apache 2.0 |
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

Sixteen support tickets in English, German and French. The column `vec` fills itself:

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
| `max_tokens` | the limit of the model, 128 | read at most this many tokens; 128 are about 80 to 100 English words |

**Returns** `ARRAY[FLOAT, 384]`. NULL for a NULL text.

**Use it for** a search text, for new rows as a column `DEFAULT`, and for small sets. For a whole table, `embed_rows` is about 7 times faster.

**Example.** Search for a problem, not for words. The search text is English; the best hit is French, and no hit contains the words "sign in":

```sql
SELECT id, body, ROUND(COSINE_SIMILARITY(vec, vai.embed('I cannot sign in')), 2) AS similarity
FROM tickets ORDER BY similarity DESC LIMIT 3;
```
```
 id |                         body                          | similarity
----+-------------------------------------------------------+------------
  9 | Je ne peux plus me connecter                          |       0.61
  7 | I forgot my password and the reset mail does not come |       0.51
  8 | The app says my account is locked                     |       0.46
```

**Good to know**

- A column `DEFAULT vai.embed(body)` works with INSERT and COPY. An UPDATE of the text does not renew the vector: update the vector column too.
- Longer texts are cut after `max_tokens`. The rest does not count.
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
 101 |        384 |        0.522 |         0.196
 102 |        384 |       -0.005 |        -0.358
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

**Use it for** choosing the rows to mark. In our test, 200 well-chosen examples gave a mean F1 of 83, 200 random ones 73.

**Example, first round.** There is no rule yet, so a sentence describes the question:

```sql
SELECT s.id, s.reason, ROUND(s.score, 2) AS score, t.body
FROM (SELECT vai.suggest(id, COSINE_SIMILARITY(vec, vai.embed('I want to leave and cancel my contract'))
             USING PARAMETERS n = 6, first = true) OVER () FROM tickets) s
JOIN tickets t USING (id) ORDER BY s.reason, s.score DESC;
```
```
 id | reason | score |                    body
----+--------+-------+--------------------------------------------
 14 | high   |  0.81 | Ich kündige meinen Vertrag zum Monatsende
 13 | high   |  0.49 | Please close my account, I have had enough
 16 | high   |  0.48 | How do I cancel one item in my order?
  4 | random |  0.25 | You charged my card twice for one order
 12 | random |  0.21 | Why is there an extra fee on my invoice?
  2 | random |  0.16 | The box was empty when I opened it
```

**Example, next round.** Now with the rule from [`vai.learn`](#vailearn) below. It asks about tickets 5 and 16, exactly the two where the rule is least sure:

```sql
SELECT s.id, s.reason, ROUND(s.score, 2) AS score, t.body
FROM (SELECT vai.suggest(id, vai.predict(vec, rule) USING PARAMETERS n = 4) OVER ()
      FROM tickets CROSS JOIN rules WHERE name = 'wants to leave') s
JOIN tickets t USING (id) ORDER BY s.reason DESC, s.id;
```
```
 id | reason | score |                    body
----+--------+-------+--------------------------------------------
  5 | unsure |  0.54 | I am moving to another provider next month
 16 | unsure |  0.45 | How do I cancel one item in my order?
  2 | random |  0.22 | The box was empty when I opened it
 14 | high   |  0.89 | Ich kündige meinen Vertrag zum Monatsende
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
       18 |         8 |  0.53 | vai-rule 1 model=- dimensions=384 threshold=0.5 bias=-1.4114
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
       20 |          4 |        0.85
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

**Example.** How many customers may leave, by region? A question about meaning becomes ordinary SQL:

```sql
SELECT region, COUNT(*) AS tickets_at_risk
FROM tickets WHERE vai.matches(vec, (SELECT rule FROM rules WHERE name = 'wants to leave')) GROUP BY region ORDER BY region;
```
```
 region | tickets_at_risk
--------+-----------------
 East   |               2
 North  |               1
 South  |               1
```

These are tickets 5, 13, 14 and 15: all four customers who want to leave, and nobody else.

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

**Example.** The seven tickets with the highest probability. The rule learned from English sentences only, and the German ticket is at the top. Ticket 16 contains
the word "cancel", and the rule still says no:

```sql
SELECT id, body, vai.matches(vec, rule) AS leaves, ROUND(vai.predict(vec, rule), 2) AS probability
FROM tickets CROSS JOIN rules WHERE name = 'wants to leave' ORDER BY probability DESC LIMIT 7;
```
```
 id |                              body                              | leaves | probability
----+----------------------------------------------------------------+--------+-------------
 14 | Ich kündige meinen Vertrag zum Monatsende                      | t      |        0.89
 13 | Please close my account, I have had enough                     | t      |        0.77
 15 | Your competitor offers the same for half the price, so goodbye | t      |         0.6
  5 | I am moving to another provider next month                     | t      |        0.54
 16 | How do I cancel one item in my order?                          | f      |        0.45
  9 | Je ne peux plus me connecter                                   | f      |        0.43
  8 | The app says my account is locked                              | f      |        0.34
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
SELECT id, body, vai.category(vec, rule) AS topic, ROUND(vai.predict(vec, rule), 2) AS probability
FROM tickets CROSS JOIN rules WHERE name = 'topic' ORDER BY id;
```
```
 id |                              body                              |  topic   | probability
----+----------------------------------------------------------------+----------+-------------
  1 | My parcel never arrived                                        | delivery |        0.86
  2 | The box was empty when I opened it                             | delivery |        0.42
  3 | Mein Paket ist seit zwei Wochen verschwunden                   | delivery |         0.7
  4 | You charged my card twice for one order                        | billing  |        0.71
  5 | I am moving to another provider next month                     | leaving  |        0.49
  6 | La facture de ce mois est fausse                               | delivery |        0.45
  7 | I forgot my password and the reset mail does not come          | login    |        0.79
  8 | The app says my account is locked                              | login    |        0.84
  9 | Je ne peux plus me connecter                                   | login    |        0.53
 10 | Thank you, the technician was great                            | delivery |        0.36
 11 | Where is my order? It should have been here on Monday          | delivery |        0.82
 12 | Why is there an extra fee on my invoice?                       | billing  |        0.91
 13 | Please close my account, I have had enough                     | leaving  |        0.66
 14 | Ich kündige meinen Vertrag zum Monatsende                      | leaving  |        0.79
 15 | Your competitor offers the same for half the price, so goodbye | billing  |        0.55
 16 | How do I cancel one item in my order?                          | leaving  |        0.56
```

Read it with the probability. Of the 12 answers with 0.5 or more, 10 are right. Tickets 15 and 16 are wrong, and more examples are the cure: with 20 per category
instead of 5, 93% were right in our tests.

**Good to know**

- Every row gets a category, also one that fits none, such as ticket 10. Treat answers below 0.5 as "unknown":
  `CASE WHEN vai.predict(vec, rule) >= 0.5 THEN vai.category(vec, rule) END`.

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
SELECT c.id, t.body, c.category, ROUND(c.probability, 2) AS probability
FROM (SELECT vai.classify(id, body USING PARAMETERS categories = 'delivery problem|invoice or payment|login problem|customer wants to leave')
             OVER (PARTITION BY MOD(HASH(id), 16)) FROM tickets) c
JOIN tickets t USING (id) ORDER BY c.id;
```
```
 id |                              body                              |        category         | probability
----+----------------------------------------------------------------+-------------------------+-------------
  1 | My parcel never arrived                                        | delivery problem        |           1
  2 | The box was empty when I opened it                             | login problem           |         0.9
  3 | Mein Paket ist seit zwei Wochen verschwunden                   | delivery problem        |        0.99
  4 | You charged my card twice for one order                        | invoice or payment      |        0.89
  5 | I am moving to another provider next month                     | customer wants to leave |           1
  6 | La facture de ce mois est fausse                               | invoice or payment      |           1
  7 | I forgot my password and the reset mail does not come          | login problem           |        0.87
  8 | The app says my account is locked                              | login problem           |           1
  9 | Je ne peux plus me connecter                                   | login problem           |           1
 10 | Thank you, the technician was great                            | invoice or payment      |        0.69
 11 | Where is my order? It should have been here on Monday          | delivery problem        |        0.91
 12 | Why is there an extra fee on my invoice?                       | invoice or payment      |           1
 13 | Please close my account, I have had enough                     | customer wants to leave |           1
 14 | Ich kündige meinen Vertrag zum Monatsende                      | customer wants to leave |           1
 15 | Your competitor offers the same for half the price, so goodbye | customer wants to leave |        0.86
 16 | How do I cancel one item in my order?                          | customer wants to leave |        0.87
```

Of the 14 tickets that fit a category, 13 are right, in three languages. The empty box (2) is wrong. Tickets 10 and 16 fit no category and get one anyway.

**Good to know**

- It is for choosing between categories, not for yes/no questions or negation.
- It reads every text with a large model: 200 short texts took 5 to 9 seconds. For large tables use `vai.learn` and `vai.category`.
- The authors of the model name English, French, German, Italian, Portuguese and Spanish. We also tested Hebrew: 84% right.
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
     2 |            4 | 0.179 | Delivery takes two to four working days. You get a message with a link to f
     3 |            6 | 0.102 | Refunds are paid to the card you used. The money is usually there five work
     4 |            3 | 0.098 | You can change the delivery address until the parcel leaves our warehouse.
     5 |            5 | 0.042 | Items on sale can be exchanged but not refunded.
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
With 50 marked examples, the mean F1 rose from 64 to 78 when a concept chose the first rows.

**Example.** What is there, and which tickets should be marked first for the question "who wants to leave?":

```sql
SELECT concept, version, model FROM vai.concept_rules ORDER BY concept;
```
```
        concept         | version | model
------------------------+---------+--------
 account_access_problem | 0.2.0   | minilm
 churn_threat           | 0.1.0   | minilm
 delivery_problem       | 0.1.0   | minilm
 legal_threat           | 0.3.0   | minilm
 payment_complaint      | 0.2.0   | minilm
 praise                 | 0.1.0   | minilm
 product_defect         | 0.2.0   | minilm
 refund_request         | 0.2.0   | minilm
 request_for_human      | 0.1.0   | minilm
 urgent_request         | 0.3.0   | minilm
```
```sql
SELECT s.id, s.reason, ROUND(s.score, 2) AS score, t.body
FROM (SELECT vai.suggest(id, vai.predict(vec, rule) USING PARAMETERS n = 6, first = true) OVER ()
      FROM tickets CROSS JOIN vai.concept_rules WHERE concept = 'churn_threat' AND model = 'minilm') s
JOIN tickets t USING (id) ORDER BY s.reason, s.score DESC;
```
```
 id | reason | score |                              body
----+--------+-------+----------------------------------------------------------------
 14 | high   |  0.94 | Ich kündige meinen Vertrag zum Monatsende
 15 | high   |  0.93 | Your competitor offers the same for half the price, so goodbye
  5 | high   |  0.91 | I am moving to another provider next month
 12 | random |  0.73 | Why is there an extra fee on my invoice?
  4 | random |  0.41 | You charged my card twice for one order
  2 | random |  0.01 | The box was empty when I opened it
```

All three rows with the reason `high` are customers who want to leave.

## Disclaimer

This work is provided "as is", without warranty of any kind, express or implied. It is a personal demonstration: a use case of what a Vertica UDx can do.
It is not part of Rocket Software's Vertica offering and is not supported by Rocket Software. All product names, trademarks and brands mentioned here
belong to their respective owners and are used for identification and reference only.
