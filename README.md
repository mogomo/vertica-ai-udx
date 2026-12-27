# vertica-ai-udx: AI functions in SQL for Vertica, no LLM needed

`vai` is a C++ UDx library that lets a query understand text: search by meaning, learn a question from a few marked examples, sort
texts into categories, put the best search results first. Small open models run **inside Vertica, on the CPU**. There is no LLM server to
run, no GPU, no Python, and no text leaves the database.

```sql
SELECT region, COUNT(*)
FROM tickets
WHERE vai.matches(vec, (SELECT rule FROM rules WHERE name = 'wants to cancel'))
GROUP BY region;
```

| Function | What it does | Measured |
|---|---|---|
| [`embed`, `embed_rows`](#embed-texts-as-vectors) | text to vector, 50+ languages | 1,951 short texts per second |
| [`learn`](#learn-a-question-from-examples), `predict`, `matches`, `category` | learn a yes/no question or up to 31 categories from marked examples, then apply the rule to every row | 100,000 rows in 0.35 s (yes/no), 1.0 s (10 categories) |
| [`suggest`](#which-rows-to-mark-suggest) | says which rows to mark next | 200 well-chosen examples: F1 83 instead of 73 with random ones |
| [`classify`](#classify-without-examples) (optional) | choose one of the categories named in the query, no examples | 88% right, slow |
| [`rerank`](#rerank-the-best-results) (optional) | put the best search results into a better order | nDCG@10 English 85 to 96, Hebrew 66 to 82 |

Speeds are from one workstation (Intel Core Ultra 7 165H, 22 threads), one run each. How and with what limits: [Results](#results).

## Quick start

On a Vertica node, as the database administrator. The output is real; the whole example is
[examples/quickstart.sql](examples/quickstart.sql).

```
scripts/get_models.sh        # downloads ONNX Runtime and the default model, checks them
make && make test
make deploy                  # vsql settings come from the environment (VSQL_USER, VSQL_PASSWORD, ...)
```

**Search by meaning, across languages.** New rows embed themselves:

```sql
CREATE TABLE tickets (id INT, body VARCHAR(4000), vec ARRAY[FLOAT, 384] DEFAULT vai.embed(body));

SELECT id, body, ROUND(COSINE_SIMILARITY(vec, vai.embed('delivery problem')), 2) AS similarity
FROM tickets ORDER BY similarity DESC LIMIT 4;
```
```
 id |                         body                          | similarity
----+-------------------------------------------------------+------------
  1 | My parcel never arrived                               |       0.46
  3 | Mein Paket ist seit zwei Wochen verschwunden          |       0.37
  5 | I was billed for a plan I cancelled in March          |       0.33
 11 | Where is my order? It should have been here on Monday |       0.31
```

**Learn from examples.** Fifteen marked English sentences, five per topic, make a rule. It also works on the German and the last French ticket:

```sql
INSERT INTO rules SELECT 'topic', rule FROM (SELECT vai.learn(vec, topic) OVER () FROM examples) r;

SELECT t.id, t.body, vai.category(t.vec, r.rule) AS topic, ROUND(vai.predict(t.vec, r.rule), 2) AS probability
FROM tickets t CROSS JOIN rules r WHERE r.name = 'topic' ORDER BY t.id;
```
```
 id |                         body                          |  topic   | probability
----+-------------------------------------------------------+----------+-------------
  1 | My parcel never arrived                               | delivery |        0.86
  2 | The box was empty when I opened it                    | delivery |        0.45
  3 | Mein Paket ist seit zwei Wochen verschwunden          | delivery |        0.75
  4 | You charged my card twice for one order               | billing  |        0.81
  5 | I was billed for a plan I cancelled in March          | delivery |        0.45
  6 | La facture de ce mois est fausse                      | delivery |        0.48
  7 | I forgot my password and the reset mail does not come | login    |        0.83
  8 | The app says my account is locked                     | login    |         0.9
  9 | Je ne peux plus me connecter                          | login    |        0.67
 10 | Thank you, the technician was great                   | delivery |        0.46
 11 | Where is my order? It should have been here on Monday | delivery |        0.83
 12 | Why is there an extra fee on my invoice?              | billing  |        0.93
```

Look at the probability. All eight answers of 0.5 or more are right. Below 0.5 are two mistakes (5 and 6) and a text that fits no topic (10). Treat
answers below 0.5 as "unknown", and mark more examples: 20 per category gave 93% right answers in our tests.

## Why

- **A database finds, counts and joins text. It does not understand it.** `LIKE '%cancel%'` misses "I am looking at other providers" and finds
  "how do I cancel one item?".
- **An LLM understands more, but it reads every row again for every question.** A local 26B LLM needed about half a second per
  short message on our workstation, so days for a million. Here a text is embedded once (a million short texts: about 10 minutes). After that, a new question costs a few examples and a fraction of a second.
- **You decide what a question means.** "Is this a refund request?" has borders that only you know. `learn` takes them from your examples, not from
  a prompt.

When an LLM is the better tool: summaries, writing text, long documents, subtle questions for which you have no examples. `vai` does none of these.

## Install

**Needed:** Vertica with its C++ SDK, g++ with C++17, `make`, `curl`, `vsql`, and a database administrator. Tested on x86_64 with Vertica 26.4 (one node,
g++ 15) and Vertica 26.3 (Eon Mode, 5 nodes, RHEL 8.10, g++ 8.5). There are downloads for aarch64, but it is not tested.

| Step | Command |
|---|---|
| Models and ONNX Runtime | `scripts/get_models.sh` |
| Build, and test without Vertica | `make && make test` |
| Install, and test in the database | `make deploy`, `make test_sql` |
| Ready-made concepts (optional) | `scripts/install_concepts.sh` |
| Better search results (optional) | [`rerank`](#rerank-the-best-results) |
| Categories without examples (optional) | [`classify`](#classify-without-examples) |
| Remove everything | `make undeploy` |

- **No network on the node?** `scripts/get_models.sh --download_only` on another machine, copy `third_party/download`, then
  `scripts/get_models.sh --from=DIR` on the node.
- **Several models:** `make deploy MODELS="minilm e5-small"`. Then name one in each call: `USING PARAMETERS model = 'minilm'`.
- **Disk:** about 300 to 350 MB on every node with the default model.
- **Everything runs fenced**, in a process of its own. A crash does not stop the database.
- **Rights for other users:** `GRANT USAGE ON SCHEMA vai` and `GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA vai`.

> **Warning: never use CASCADE to remove `vai`.** With `DROP LIBRARY ... CASCADE`, if a table has a column `DEFAULT vai.embed(...)`, Vertica 26.4 drops
> **the whole table with its rows**, without a message. `make undeploy` never uses CASCADE: it stops and names the table. Then run
> `ALTER TABLE ... ALTER COLUMN ... DROP DEFAULT` (the vectors stay) and repeat.

## Use

### Embed: texts as vectors

```sql
vai.embed(text [USING PARAMETERS model, max_tokens])                               -- ARRAY[FLOAT, 384]
vai.embed_rows(id, text [USING PARAMETERS model, max_tokens]) OVER (PARTITION BEST)  -- id, vec
```

- **`embed_rows` for tables** (1,951 short texts per second), **`embed` for a search text or new rows** (281 per second, 11 ms for one).
- As a column DEFAULT, `embed` works with INSERT and COPY. An UPDATE of the text does not renew the vector.
- The default model reads the first 128 tokens, about 80 to 100 English words. Longer texts are cut.
- Vectors from different models cannot be compared. Keep the model name with the table.
- On another type of processor the 8-bit model gives slightly different vectors (cosine at least 0.99). Search and rules work across them: one rule gave the
  same answer for all 2,000 texts on two processor types. But never compare vectors for equality.

### Learn a question from examples

```sql
vai.learn(vec, label BOOLEAN) OVER ()   -- rule, examples, positives, cv_f1
vai.learn(vec, label VARCHAR) OVER ()   -- rule, examples, categories, cv_accuracy
vai.matches(vec, rule)                  -- BOOLEAN, for a yes/no rule
vai.category(vec, rule)                 -- VARCHAR, for a rule with categories
vai.predict(vec, rule)                  -- FLOAT: probability of yes, or of the chosen category
```

- A rule is a text of about 5 KB (25 KB with 12 categories). Keep it in a table of yours: it is versioned, backed up and granted like any other row.
- `PARTITION BY` learns one rule per group in one statement.
- **How many examples?** Yes/no: 200 as a start, 1,000 for difficult questions. Categories: 20 each. At most 31 categories.
- `cv_f1` and `cv_accuracy` come from cross-validation on your examples. They are a guide, not a promise.
- `learn` needs examples of both answers. Number labels need `::VARCHAR`.

### Which rows to mark: suggest

For yes/no questions. Choosing the examples well matters more than anything else: with 200 random examples the mean F1 was 73, with these rounds 83.

```sql
-- first round: 20 rows, half of them close to your question, half random
SELECT vai.suggest(id, COSINE_SIMILARITY(vec, vai.embed('customer wants to cancel')) USING PARAMETERS n = 20, first = true) OVER ()
FROM tickets;

-- mark them, learn a rule, then again and again: the 10 rows that teach the rule most
SELECT vai.suggest(id, vai.predict(vec, rule)) OVER ()
FROM tickets CROSS JOIN rules
WHERE name = 'wants to cancel' AND id NOT IN (SELECT id FROM marks);
```

### Ready-made concepts: a better first round

[pack/](pack/README.md) holds ten customer support concepts (refund request, legal threat, delivery problem and others) as example sentences in English and Hebrew.
`scripts/install_concepts.sh` turns them into rules in `vai.concept_rules`.

**They are a starting point, not finished filters.** Used alone they were poor (F1 mostly 12 to 66). Used to choose the first rows to mark, they raised the
mean F1 with 50 marked examples from 64 to 78.

### Classify without examples

An optional library with a larger model (1.1 GB, stored twice on every node).

```
scripts/get_models.sh classify && make classify && make deploy_classify
```

```sql
SELECT vai.classify(id, body USING PARAMETERS categories = 'delivery problem|refund|login') OVER (PARTITION BY MOD(HASH(id), 16))
FROM tickets WHERE created > CURRENT_DATE - 1;      -- id, category, probability
```

- **Only for choosing one of several named categories.** It does not work for yes/no questions or negation.
- **Slow:** 200 short texts in 5 to 9 seconds. Use it after a filter.
- The authors of the model name English, French, German, Italian, Portuguese and Spanish. We also tested Hebrew: 84% right, against 88% on average.
- **Texts that fit no category get one anyway**, and the probability hardly shows it. If you have many of them, use `learn`.
- With 20 marked examples per category, `learn` is better (93% against 88%) and thousands of times faster on embedded rows.

### Rerank the best results

An optional library (268 MB, stored twice on every node). Embeddings find the best 20 rows fast; `rerank` reads the question and each row together and puts them into a
better order.

```
scripts/get_models.sh rerank && make rerank && make deploy_rerank
```
```sql
WITH q AS (SELECT query, vai.embed(query) AS query_vec FROM (SELECT 'How long does a refund take?'::VARCHAR AS query) x),
     best AS (SELECT id, query, body FROM articles CROSS JOIN q
              ORDER BY COSINE_SIMILARITY(vec, query_vec) DESC LIMIT 20)
SELECT id, score FROM (SELECT vai.rerank(id, query, body) OVER (PARTITION BY MOD(HASH(id), 16)) FROM best) r
WHERE score IS NOT NULL ORDER BY score DESC;
```

- **20 rows take about 0.5 s** (0.8 s for the first call of a session), 100 rows 2 to 3 s. Use it for the best results of a search, not for a table.
- Use the `OVER` clause of the example. With `PARTITION BEST` the same 20 rows took 2.2 s.
- `score` is for the order of one search. It is not a probability.
- It cannot find what is not among the 20.

## Results

All numbers, also the bad ones: [results/RESULTS.md](results/RESULTS.md). Quality is F1 in percent, or the share of right answers.

**Yes/no questions, `learn` against an LLM that reads every row.** Ten questions on public data: bank messages (Banking77), shop chats (ABCD), consumer
complaints (CFPB).

| | Mean F1 |
|---|---:|
| Claude Opus 5.6, no examples | 89.8 |
| `learn`, 1,000 examples | 88.3 |
| `learn`, 200 examples | 83.1 |
| `learn`, 50 examples | 70.2 |

- **We had set the limit at 5 points behind the LLM with 200 examples, and missed it: 6.7 points** (95% interval 4.7 to 8.9). The run with 1,000 examples came after that.
- **Short messages and chats: 3.5 points behind. Long complaints: about 20.** Reading the whole text, or a larger model, did not help. Long documents are a weak point.
- On two questions `learn` was better than the LLM, because it learned how the people who labelled the data draw the border. Without these two the gap is about 11.
- Hebrew is behind English: 77.9 against 87.8 on the same messages.

**Categories.** 200 texts from each set, 8 or 10 categories:

| | Bank messages | Shop chats | Voice commands, English | Voice commands, Hebrew | Mean |
|---|---:|---:|---:|---:|---:|
| `learn`, 20 examples per category | 97.5 | 97.5 | 93.5 | 84.5 | **93.3** |
| `classify`, no examples | 91.0 | 90.0 | 87.5 | 84.0 | **88.1** |

**Search**, 488 passages (Belebele), 150 questions per language, everything in SQL, nDCG@10:

| | English | Hebrew |
|---|---:|---:|
| `embed` | 84.7 | 66.2 |
| `embed`, then `rerank` of the best 20 | **96.3** | **82.1** |

**Same results as the originals.** The tokenizer gave the same tokens as the Hugging Face library in 1.2 million comparisons for each of 11 models, and in 0.9 million for the `rerank` model. `embed` matches the
Python original on the same processor, `learn` matches scikit-learn (probabilities to 0.0000003).

## Limits

- Long texts: only the start is read (see above).
- Texts are understood one by one. There is no summary, no free question, no extraction of names or dates.
- The quality numbers come from public data sets in English and Hebrew. Your texts differ: keep some marked rows aside and check.
- Not tested: aarch64, memory with many long texts, nodes added after the installation.

## More

[Design](docs/design.md) · [What we found out about Vertica UDx](docs/VERTICA_NOTES.md) · [Tokenizer](docs/tokenizer.md) · [All results](results/RESULTS.md) ·
[Concept pack](pack/README.md) · [Third-party software and models](THIRD_PARTY_NOTICES.md)

## License

[MIT](LICENSE). The models and ONNX Runtime have their own licenses, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Disclaimer

This repository is provided "as is", without warranty of any kind, express or implied. It is a
personal demonstration: a use case of what a Vertica UDx can do. It is not part of Rocket Software's Vertica offering and is not
supported by Rocket Software. All product names, trademarks and brands mentioned here
belong to their respective owners and are used for identification and reference only.
