# Design of version 1

**Status:** `embed`, `embed_rows`, `learn`, `predict`, `matches`, `category`, `suggest`, `classify` and `rerank` are built. What is marked as a proposal or as open is not. The design rests on the measurements in [VERTICA_NOTES.md](VERTICA_NOTES.md), made with one model on one
x86_64 node, and checked for function on a 5-node Eon cluster with RHEL 8.10. What is not measured is marked.

## In short

- ONNX Runtime runs inside a fenced UDx process, one shared model per process, one thread per function instance.
- Two forms of `embed`: a scalar function for queries and new rows, a transform function for bulk work.
- `learn` returns its rule as text. The customer keeps it in a table. `predict`, `matches` and `category` take the rule as an argument.
- Runtime, model and tokenizer travel with the library (`DEPENDS`), so every node has them.

## Functions

```sql
-- Embed one text. For a query text, for new rows, for a small filtered set. One thread per node.
vai.embed(text VARCHAR | LONG VARCHAR
          [USING PARAMETERS model = 'NAME', max_tokens = N])  RETURNS ARRAY[FLOAT, dimensions]

-- Embed many rows. 7 times faster than embed() on the test machine. The id can have any simple type.
vai.embed_rows(id, text VARCHAR | LONG VARCHAR
          [USING PARAMETERS model, max_tokens]) OVER (PARTITION BEST)  RETURNS (id, vec ARRAY[FLOAT, dimensions])

-- Learn a rule from marked examples, one rule per partition.
vai.learn(vec ARRAY[FLOAT], label BOOLEAN [USING PARAMETERS model = 'NAME']) OVER ([PARTITION BY ...])
          RETURNS (rule VARCHAR(65000), examples INT, positives INT, cv_f1 FLOAT)

-- The same for several categories: the label is the name of the category.
vai.learn(vec ARRAY[FLOAT], label VARCHAR [USING PARAMETERS model = 'NAME']) OVER ([PARTITION BY ...])
          RETURNS (rule VARCHAR(65000), examples INT, categories INT, cv_accuracy FLOAT)

-- Use a rule. predict gives a probability, matches says whether it reaches the threshold in the rule.
-- category gives the most probable category; predict with such a rule gives the probability of that one.
vai.predict(vec ARRAY[FLOAT], rule VARCHAR)  RETURNS FLOAT
vai.matches(vec ARRAY[FLOAT], rule VARCHAR)  RETURNS BOOLEAN
vai.category(vec ARRAY[FLOAT], rule VARCHAR) RETURNS VARCHAR(128)

-- Which rows to mark next. Leave out marked rows with WHERE.
vai.suggest(id, score FLOAT [USING PARAMETERS n = 10, first = false, seed = 1]) OVER ()
          RETURNS (id, reason VARCHAR, score FLOAT)

-- One of several categories that are only named, without examples. Optional library, see 14.
vai.classify(id, text VARCHAR | LONG VARCHAR USING PARAMETERS categories = 'refund|delivery problem|...' [, max_tokens = 512])
          OVER (PARTITION BEST)  RETURNS (id, category VARCHAR, probability FLOAT)

-- How well each passage answers the query, 0 to 1, higher is better: a better order for the first results of a
-- vector search. Optional library, see 15.
vai.rerank(id, query VARCHAR | LONG VARCHAR, passage VARCHAR | LONG VARCHAR [USING PARAMETERS max_tokens = 512])
          OVER (PARTITION BY MOD(HASH(id), 16))  RETURNS (id, score FLOAT)
```

How they are used:

```sql
-- first load
INSERT INTO ticket_vec SELECT vai.embed_rows(id, body) OVER (PARTITION BEST) FROM tickets;

-- new rows embed themselves
CREATE TABLE tickets (id INT, body VARCHAR(4000), vec ARRAY[FLOAT, 384] DEFAULT vai.embed(body));

-- mark examples: a first round by similarity, then rounds with the rule so far
SELECT vai.suggest(id, sim USING PARAMETERS n = 20, first = true) OVER ()
FROM (SELECT id, COSINE_SIMILARITY(vec, vai.embed('The customer wants to leave')) AS sim FROM tickets) t;
SELECT vai.suggest(id, p) OVER () FROM (SELECT id, vai.predict(vec, rule) AS p FROM tickets CROSS JOIN last_rule
WHERE id NOT IN (SELECT id FROM examples)) t;

-- learn, keep the rule, use it
INSERT INTO rules SELECT 'churn', rule FROM (SELECT vai.learn(vec, label) OVER () FROM examples) r;
SELECT region, COUNT(*) FROM tickets
WHERE vai.matches(vec, (SELECT rule FROM rules WHERE name = 'churn')) GROUP BY region;

-- several categories: about 20 marked examples of each; improbable answers become 'unknown'
INSERT INTO rules SELECT 'topic', rule FROM (SELECT vai.learn(vec, topic) OVER () FROM topic_examples) r;
SELECT topic, COUNT(*) FROM (SELECT CASE WHEN vai.predict(vec, rule) >= 0.5 THEN vai.category(vec, rule) ELSE 'unknown' END AS topic
FROM tickets CROSS JOIN rules WHERE name = 'topic') t GROUP BY topic;

-- categories without examples, after a filter. For less than about 10,000 rows this OVER clause is faster, see 14.
SELECT vai.classify(id, body USING PARAMETERS categories = 'delivery problem|wrong invoice|other') OVER (PARTITION BY MOD(HASH(id), 16))
FROM tickets WHERE created > NOW() - INTERVAL '1 day';

-- search: the query text is embedded once, not once per row
SELECT id FROM tickets ORDER BY COSINE_SIMILARITY(vec, vai.embed('parcel lost')) DESC LIMIT 10;

-- better search: take the best 20 by similarity, then let rerank put them in order. See 15.
WITH q AS (SELECT query, vai.embed(query) AS query_vec FROM (SELECT 'How long does a refund take?'::VARCHAR AS query) x),
     best AS (SELECT id, query, body FROM articles CROSS JOIN q
              ORDER BY COSINE_SIMILARITY(vec, query_vec) DESC LIMIT 20)
SELECT id, score FROM (SELECT vai.rerank(id, query, body) OVER (PARTITION BY MOD(HASH(id), 16)) FROM best) r
WHERE score IS NOT NULL ORDER BY score DESC;
```

`classify` chooses one of several categories that are only named, without examples. That is its only use: it does not answer yes/no questions. `extract` is not part of
version 1.

## Decisions and reasons

**1. Runtime: the prebuilt ONNX Runtime, loaded with `dlopen`, C API only.** It runs on RHEL 8.10 and fits EL 9 by its symbol versions, brings no conflict,
and a missing file gives a clear message instead of a library that does not load. The version is pinned: EL 8 has no reserve.

**2. Fenced only.** ONNX Runtime is 35 MB of foreign code; a crash must not stop the database. Fencing cost 13% at most in our tests.
`predict`, `matches` and `category` are small enough to run unfenced later, as an option for the administrator. Not tested.

**3. One session per process, one ONNX thread per instance.** This was the fastest and smallest variant. Vertica decides the number of instances from
the memory we declare, so we start no threads and declare honest numbers. First proposal per instance: 64 MB for int8, 128 MB for fp32.

**4. int8, one text per batch, weights in a second file.** An IMMUTABLE function must give the same vector for the same text, and int8 with
several texts per batch does not. Price: 13% to 26% of the speed. fp32 may use batches, but is 2.1 to 2.4 times slower and needs three times the memory. Whether
int8 is good enough is decided by the quality test. If it is not: fp32 with batches of 32.

**4a. Rule for different processors.** The same text can get a slightly different int8 vector on another processor (5% of short texts, 13.5% of longer mixed ones; lowest cosine 0.9946, best search hit unchanged in our test).
So:

- Vectors made on different processors may be mixed for search and for learned rules. With one rule and 2,000 real texts, no text changed sides; the largest
  difference of a probability was 0.045. A row nearer to the threshold than that can change.
- After a move to new hardware nobody has to embed again for search.
- Never use a vector as a key, compare it for equality or hash it. Not with fp32 either: it differs in the last digits.
- `embed` stays IMMUTABLE. On a cluster with mixed hardware that is only true within this tolerance; this goes into the user documentation.
- An install check, `vai.self_test()`, embeds a few fixed texts on every node and compares them with stored values: cosine at least 0.99 for int8 and 0.99999 for
  fp32 (first proposal). It finds a processor on which the int8 kernels behave badly.
- Who needs the same numbers on every processor, to about 6 digits, takes fp32.

**5. Model files with DEPENDS.** Vertica copies them to all nodes and keeps them with the library. Names must be unique in one folder:
`<model>.onnx`, `<model>.onnx.data`, `<model>.tok`, and `<model>.model`, the description: dimensions, tokens, pooling, normalization, prefix, padding, batch and
memory. The code knows nothing about a certain model. Checked with three: all give the vectors of the Python reference. With one model
installed, `model` is not needed; with several it is, and the error message lists them. Price: twice the size on each node, and a new model means replacing the library. A path
as parameter is left out on purpose: any user could then make the server open any file.

**6. The rule is an argument, not a parameter.** Parameters accept only constants, so `matches(vec USING PARAMETERS concept = '...')` cannot read a table. The form
with a subquery works in WHERE and in views, and rights and backup of the rule are those of a normal table. A rule is text: format version, model name, dimensions,
threshold, bias, weights, and an end mark, so that a rule that was cut off is refused. 4.8 KB for 384 dimensions, 49 KB for 3,072, the largest number.
The text is not trusted: everything that `learn` does not write is refused.

**7. Concepts:** the pack holds texts. An install step embeds them with the installed model, calls `learn` for each concept, and fills a
table `vai.concept_rules (concept, version, model, rule)`. `matches` then works the same for our concepts and for the customer's own.

**8. Own training code.** `LOGISTIC_REG` refuses array columns, and refuses 200 examples with 384 columns. A transform function is enough; an aggregate
cannot read arrays without a server crash (found in the vvector project).

**8a. Method of `learn`:** logistic regression as in scikit-learn with balanced class weights and threshold 0.5. C = 7.5 / spread, where the spread is the mean squared distance of the examples to their mean. The quality test with `minilm` used C = 10, which is about the same for that model. `e5-small` puts all texts close together, so with C = 10 its probabilities stayed near 0.5 (quality/spread.py).
Probabilities agree with scikit-learn to 4e-9.

- **Every vector is scaled to length 1**, in `learn`, `predict` and `matches`. The vectors of `minilm` have a length of about 5, and the settings are only right for length 1. So
  vectors with and without normalization can be used. A vector of zeros, or with a NULL inside, is an error in `learn` and gives NULL in `predict` and `matches`.
- The order of the rows does not matter: `learn` sorts the examples first, and gives the same rule to the last byte.
- `cv_f1` is the F1 from 5-fold cross-validation, NULL if a class has fewer than 5 examples. It is often too low for examples from `suggest`, because those are the
  difficult ones, and it is no promise for all data: with 200 examples it was 0.79 and 0.86 where the real F1 was 0.83 and 0.83.
- At most 10 million numbers per rule, 26,000 examples with 384 dimensions.

**8b. `suggest`** copies the way of choosing from the quality test, where it was worth 10 points of F1 against random examples. First round: half with the highest
score, half random. Later, of 10 rows: 5 nearest to 0.5, 2 with the highest probability, 3 random. The memory does not depend on the number of rows, and the same rows and seed give
the same choice. If the first round finds only one class, `learn` says so; then run the first round again without the marked rows.

**8c. Several categories.** The same settings, as multinomial logistic regression (softmax). Copied from the quality test, where 20 marked examples per category put 93.5% of the rows
into the right one (mean of four data sets with 8 or 10 categories). In SQL with int8: 93.3%.

- Rule format 2 keeps the weights as 32-bit numbers in base64, because the rule must fit into a VARCHAR(65000). So the number of categories has a limit: **31 with 384 dimensions**, 15 with 768,
  11 with 1,024, 3 with 3,072. Above it `learn` gives an error that names the categories with the fewest examples, so that a misspelled name shows.
- Names are kept byte for byte, at most 128 bytes. Capital and small letters are different names. NULL labels do not count, an empty label is an error.
- `predict` gives the probability of the chosen category. For answers of at least 0.5 (74% to 96% of the rows), 92.6% to 98.4% were right. There is no category "none of these": a text about something
  else also gets one. A limit for the probability, or examples marked as 'other', may help; neither was tested with such texts.
- `matches` refuses such a rule, and `category` refuses a yes/no rule. Each error names the other function.
- With two categories the result is nearly the same as with yes or no, but not equal: here the weights are penalized half as much.
- `cv_accuracy` is the part of the examples that 5-fold cross-validation puts into the right category; NULL if a category has fewer than 5 examples. On the four sets it was at most 2.9
  points away from the accuracy on other rows.
- `suggest` does not know categories. Choosing the examples for them was not tested; take random ones of each category.

**9. Limits for input:**

- Only the first **64,000 bytes** of a text are read, cut before a whole character. The tokenizer's worst case is 16 bytes of memory per byte of text, so
  an instance needs about 1 MB, not 1 GB for a 32 MB text. A model with 128 tokens normally sees a few hundred characters anyway.
- `max_tokens` is 128 for this model, as its authors set it. Longer texts are cut. Splitting long texts into parts is open.
- NULL gives NULL. An empty text gives the vector of the empty text.

**10. The 60-second limit of scalar functions.** A block has up to 512 rows. At 128 tokens this should take about half a minute with fp32 on the test machine (estimate
from the short texts, not measured). `embed` must check the time and stop with its own message that names `embed_rows`.

**11. Cancel:** `cancel()` stops the running ONNX call. Vertica does not call it for scalar functions; there the process ends after about 2 s.

**12. Tokenizer:** one per process, from the compiled file, mapped read-only.

**13. Layers:** `src/engine` (runtime, batches, training), `src/classify`, `src/rerank` and `src/tokenizer` without Vertica headers; `src/udx`, `src/udx_classify` and `src/udx_rerank` only adapters.

**14. `classify` is a second library, `vai.vai_classify_lib`,** with its own files and its own `make deploy_classify` and `make undeploy_classify`. Each works without the other, and
the main library does not grow. Reason: the model (GLiNER2, 32-bit) has 1.1 GB of weights, and each node stores them twice, 2.3 GB.

- **Quality:** 88.1% of 800 rows in the right category, mean of four data sets with 8 or 10 categories. The library gives the same category as the Python package for all 800, and
  the same scores as ONNX Runtime in Python. With 20 marked examples per category, `learn` is better (93.3%) and much faster. So: `classify` to start, `learn` to stay.
- **What it does not do:** yes/no questions, and texts that belong to no category. Such a text gets one of the names too. A category 'other' may help; not tested.
- **`probability` is the share of the category in the softmax over the given names.** It compares the names with each other, not with "none of these". With other names it changes, and
  with two names it is never below 0.5. We did not measure how often answers with a certain probability are right.
- **Names:** separated by `|`, spaces around them are removed. Refused: fewer than two, empty ones, the same twice, and special tokens of the model such as `[L]`. The wording
  matters to the model; name what a person would write.
- **Length:** `max_tokens` counts categories and text together: 512 by default, 1,024 at most. The end of the text is cut, never the categories; if less than 32 tokens
  are left for the text, there is an error. Quality was tested with inputs up to 333 tokens. NULL, an empty text and one of only spaces give NULL.
- **Memory:** about 500 MB for the model in each process (session and node), and per instance 190 MB at 512 tokens; that part grows with the square of the tokens (22 MB at 128, 770 MB at 1,024).
  The function declares its working memory for `max_tokens` plus a share of the model: 500 MB divided by the number of cores. So a query with one instance on a large machine uses up
  to 480 MB more than declared. In Vertica: 48 texts of 512 tokens used 1,750 MB at most.
  On the Eon cluster (15 GB and 2 cores per node) at least 13.3 GB stayed available on every node, with 50 long texts and the SQL tests.
- **It refuses to start** if the node would have less than 1 GB of available memory left. It reads `/proc/meminfo`, so it does not see the limit of a container.
- The memory pool of ONNX Runtime is off here (on, it would keep the peak until the session ends; it is 7% faster), and each instance gives its memory back at its end.
- **Speed:** 200 texts of 81 tokens on average took 9.3 s, with `max_tokens = 128` 5.1 s: less memory per instance, so Vertica runs more of them. One instance does about 6 per second.
  For a filtered set, not for a whole large table.
- **`PARTITION BEST` is slow for small sets:** it ran one instance for 200 rows (31.9 s), 4 for 2,000 and 9 to 16 for 20,000. `PARTITION BY MOD(HASH(id), 16)` spreads any number of rows.
- **The model file is our own export** and comes from a release of this repository. `scripts/get_models.sh classify` checks it with SHA-256. An export with other tool versions may give another file, which is refused.

**15. `rerank` is a third library, `vai.vai_rerank_lib`,** by the same pattern: `scripts/get_models.sh rerank`, `make deploy_rerank`, `make undeploy_rerank`. The model is
multilingual-reranker-small (Apache 2.0, int8, 268 MB of weights; each node stores them twice).

- **Quality:** Belebele, 150 questions per language, 488 passages, the best 20 by `COSINE_SIMILARITY` with `embed`, all in SQL. nDCG@10 English 84.7 before and 96.3 after `rerank`,
  Hebrew 66.2 and 82.1. `rerank` cannot find what is not among the 20.
- **`score` is the sigmoid of the model's only output,** so it lies between 0 and 1. Use it for the order of the results of one query. It is not a tested probability: a clear answer to
  "Where is my parcel?" got 0.48. A limit such as `score > 0.5` needs a test with your own texts.
- **NULL:** a NULL, empty or blank query or passage gives a NULL score. `ORDER BY score DESC` puts NULL first in Vertica, so the example leaves such rows out.
- **Length:** `max_tokens` counts query and passage together: 512 by default, 1,024 at most. The end of the passage is cut, never the query. A query that leaves less than 32 tokens for
  the passage is an error. The model was trained with 384 tokens.
- **Speed:** 20 results (121 tokens per pair on average) take 0.8 s as the first call of a session, which loads the model, and 0.5 to 0.6 s after that; 100 results 2.1 to 2.8 s. A whole search
  as in the example above, over 488 vectors: 0.9 s, then 0.65 s. Hebrew texts need about 1.6 times as many tokens. On the Eon cluster (2 cores per node) 20
  results took 1.4 s, then 1.0 s.
- **The OVER clause matters:** `PARTITION BEST` ran 20 rows in 2.2 s. `PARTITION BY MOD(HASH(id), n)` was equally good for n = 8 to 64.
- **Memory:** 181 MB for the model in each process, and per instance 90 MB at 512 tokens, 170 MB at 1,024. 48 pairs of 512 tokens used 555 MB at most, of 1,024 tokens 943 MB. Declared
  and refused as for `classify`.
- One pair per call: the values of a pair do not depend on the other rows.

## Known weak points

- `DROP LIBRARY ... CASCADE` drops every table with a DEFAULT that uses `embed`. Our uninstall avoids it; the README must warn.
- `embed` in a column DEFAULT runs on one thread: about 280 short texts per second here. An UPDATE of the text does not renew the vector.
- `vai.matches(vec, (SELECT rule ...))` cannot stand inside an aggregate (`SUM(...)`): Vertica allows no subquery there. A join with the table of rules, or an inner
  SELECT, works.
- `embed` and `embed_rows` are two names for one thing. A user who takes `embed` for a big table waits 7 times longer.
- A vector does not say which model made it. `predict` can check only the number of dimensions. The model name belongs in a column or a table comment.
- `learn` with numbers as labels: Vertica takes the yes/no form and tries to convert them to BOOLEAN. Category numbers need `::VARCHAR`.
- Many sessions: each has its own process, at least 76 MB for int8, plus one load of the model.
- Vertica stores 8 bytes per element: 3 KB per vector with 384 dimensions, 3 GB per million before compression.

## Open points

1. An install check (`self_test`, decision 4a), aarch64, and memory with many long texts.
2. Models with a byte-level BPE tokenizer (such as granite-embedding-97m-multilingual-r2) do not work: `src/tokenizer` has BPE only in the form with a token for every byte (Gemma, mmBERT).
3. Memory to declare: on nodes with 15 GB and 2 cores the first proposal gave up to 2 instances, and the process peaked at 142 MB (int8, one text per batch, short texts). Long texts and fp32 were not measured there.
4. Another threshold than 0.5: it is in the rule, but no function sets it.
5. The points under "Still open" in the notes, first of all a node added later.
6. Backup, restore and database upgrade with 160 MB or more of dependencies.
