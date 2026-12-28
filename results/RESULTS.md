# Measurements and results

The one source for numbers in the README, the blog and the video. Every number has its conditions. "Checked" says who repeated it.
Status: **final** (can be published), **partial** (more to come), **failed** (kept on purpose).

Test machines:
- W: workstation, Intel Core Ultra 7 165H (22 threads, AVX2, no AVX-512), 61 GB, Ubuntu 26.04, Vertica 26.4.0-0
- E: Eon Mode cluster, 5 nodes with 2 cores and 15 GB each, Xeon Gold 6230R, RHEL 8.10, g++ 8.5, Vertica 26.3.0-2
- M: Apple M5 Pro, 15 cores, 48 GB (aarch64 builds)

## 1. Tokenizer (2026-12-27)

| What | Result | Conditions | Status |
|---|---|---|---|
| Same ids as Hugging Face tokenizers 0.23.3 | 0 differences in 1,219,244 comparisons per tokenizer, 11 tokenizers | 200,598 public texts in 52 languages, all code points, random and damaged text; all 11 on M, 4 on W | final; the 7 others were not repeated on W with the final code (predictable) |
| sentencepiece library, for comparison | other ids on 11,447 of 100,299 texts (11,368 of them only a trailing-space token) | same model | final |
| Speed, MiniLM-L12 tokenizer | 460,000 texts/s; Hugging Face 58,000 | W, one P-core, short texts of about 47 bytes | final |
| Speed, bert-base-uncased | 1,050,000 texts/s; Hugging Face 67,000 | same | final |
| Speed, potion-multilingual | 430,000 texts/s; Hugging Face 45,000 | same | final |
| Load time of the compiled file | 0.4 to 3.4 ms | W | final |
| Code size | about 1,700 lines of C++17, no dependencies | | final |
| Unit tests | pass on M (clang), W (g++ 15.2 and 8.5), E (g++ 8.5) | sanitizers on M and W, not on E (library missing) | final; repeated on M and E |
| Worst case | 32 MB of one repeated letter: 1 s, almost 1 GB of memory | M | final |

Details: docs/tokenizer.md

## 2. Speed of the models on CPU (test A, 2026-12-27): PASSED

Agreed limits per node: transformer model 500 short texts/s, static model 10,000.
Conditions: W, ONNX Runtime 1.32.0 from C++, outside Vertica, 22 single-thread processes, machine otherwise idle, chip at 100 to 103 C, public FAQ
texts, half English and half Hebrew. Tokenizing is not included, except where noted. Two repeats within 5%, except where noted.

| What | Texts/s | Status |
|---|---|---|
| **MiniLM multilingual, int8, short (16-32 tokens), 65 s** | **1,724** | final; checked in the raw data |
| MiniLM, fp32, short, 65 s | 613 | final; checked in the raw data |
| MiniLM, int8, short, one text per batch (as the library uses it) | 1,653 | final, 3 repeats |
| MiniLM, int8, medium (96-160 tokens) / long (256-512) | 261 / 72 | final, 8 s runs |
| Granite 97M multilingual, short, int8 / fp32 | 1,163 / 465 | final, 8 s runs |
| Static multilingual (potion-multilingual-128M), end to end with tokenizing, Python | 361,000; 35,000 on one thread | final |
| Reranker (multilingual-reranker-small), medium pairs, int8 / fp32 | 94 / 49 pairs | final |
| GLiNER2-multi, 5 labels / 5 entity types | 25 / 24 | sample: 200 texts, one process with 14 threads |
| GLiClass-x-base, 5 labels | 26 | sample: 200 texts, one process with 14 threads |

- 1 million texts with MiniLM int8, calculated: short 10 minutes, medium about 1 hour, long about 4 hours.
- A long run costs 10%: 1,876/s in the first 10 s, 1,682/s in the last 30 s of 65 s.
- Many single-thread sessions are 3.9 times faster than one session with 22 threads (443/s).
- Memory per process with 4 processes, weights shared through a mapped file: int8 175 MB to 70 MB, fp32 532 MB to 145 MB.
- C++ fp32 results match the Python originals (cosine 1.000000).

Quality of the model files (public benchmarks: English STS; Hebrew retrieval on Belebele, nDCG@10):

| Model | English STS | Hebrew retrieval |
|---|---|---|
| MiniLM fp32 / int8 | 0.844 / 0.842 | 0.680 / 0.668 |
| Granite 97M fp32 / int8 | 0.779 / - | 0.744 / 0.612 |
| Static multilingual | 0.718 | 0.590 |

- The int8 file shipped with GLiClass-small is wrong: same best label as the original for only 12 of 24 texts.

Details and raw data: results/test_a/

## 3. Quality without an LLM (test B, 2026-12-27)

Agreed limit: with 200 examples, the mean F1 of `learn` is no more than 5 points below an LLM that reads every row.

**Verdict: FAILED, narrowly.** Gap 6.7 points, 95% interval 4.7 to 8.9 (choice of rows only, not of questions). Settings were fixed on other
questions before scoring; the verdict stays, whatever later tests show.

Conditions: 10 yes/no questions on public customer texts with labels made by people; 450 rows each (q09 214, q10 183); `learn` = embeddings +
logistic regression, 200 examples chosen by active search, 5 seeds; MiniLM = paraphrase-multilingual-MiniLM-L12-v2, fp32, first 128
word pieces; static = potion-multilingual-128M; LLM = a strong hosted LLM without examples.

F1 in percent:

| Question | LLM | learn, MiniLM | learn, static | Gap LLM - MiniLM | Within 5 |
|---|---|---|---|---|---|
| q01 fee | 95.4 | 90.9 | 88.8 | 4.5 | yes |
| q02 failed payment | 91.5 | 76.1 | 76.5 | 15.4 | no |
| q03 money not arrived | 94.4 | 82.7 | 82.0 | 11.7 | no |
| q04 unknown payment | 98.3 | 86.5 | 70.6 | 11.8 | no |
| q05 refund | 77.1 | 92.0 | 86.4 | -14.9 | yes |
| q06 login | 98.1 | 92.8 | 95.1 | 5.4 | no |
| q07 website problem | 100 | 98.1 | 98.3 | 1.9 | yes |
| q08 shipping | 73.8 | 81.6 | 71.2 | -7.8 | yes |
| q09 debt collection, long texts | 79.5 | 58.5 | 52.7 | 20.9 | no |
| q10 mortgage, long texts | 89.9 | 71.5 | 67.0 | 18.4 | no |
| **Mean** | **89.8** | **83.1** | **78.9** | **6.7** | **no** |

- Short messages and chats (q01 to q08): mean gap 3.5. Long complaints (q09, q10): about 20.
- q05 and q08 flatter `learn`: it learns the labelling habits of the data, the LLM saw no examples. Without these two the gap is about 11.
- How the examples are found matters most: with 200 random examples the gap is 16.7 instead of 6.7.
- Limits: the LLM's judges could see some project notes (q05 and q13 touch them), never the labels. Second run of q05: 8 of 450 answers differ.
-

After the verdict (exploratory, same questions, MiniLM fp32, active search):

| Examples marked | Mean F1 of `learn`, 10 questions | Gap to the LLM (89.8) |
|---|---|---|
| 50 | 70.2 | 19.6 |
| 200 | 83.1 | 6.7 |
| **1,000** | **88.3** | **1.4** (95% interval -0.8 to 3.7) |

| Rare questions, 200 examples | `learn`, active search | `learn`, random examples | LLM |
|---|---|---|---|
| charged twice | 97.0 | 74 | 98.4 |
| competitor's price | 93.1 | 38 | 99.3 |
| report fraud | 91.6 | 59 | 100 |

| Same question in two languages (calendar and reminders) | English | Hebrew | Hebrew without 39 messages with "התראה" |
|---|---|---|---|
| `learn`, MiniLM | 87.8 | 77.9 | 78.0 |
| `learn`, static model | 88.4 | 80.3 | |
| LLM | 95.1 | 89.5 | 94.8 |

The Hebrew word means a notification, a notice or a warning; in 33 of the 39 messages the dataset uses it for "alarm" (alarm clock).

| Negation, own sentences | English (80) | Hebrew (40) |
|---|---|---|
| MiniLM | 94.5% correct | 92.5% |
| static model | 56% (chance) | 52% (chance) |

**Ready-made concepts (`matches`, pack 0.2.0) do NOT work alone.** F1, in brackets `learn` with 200 random examples on the same labels:

| Concept | ABCD | Banking77 | CLINC150 |
|---|---|---|---|
| payment_complaint | 53 (68) | 76 (87) | |
| account_access_problem | 66 (93) | 18 (55) | 23 (75) |
| product_defect | 54 (85) | 12 (61) | |
| refund_request | 29 (75) | 19 (86) | |
| delivery_problem | 14 (75) | 12 (58) | 18 (78), border case |
| churn_threat | | 12 (96), border case | |

They fire on messages about neighbouring problems. The labels of the datasets were not made for these concepts. No fitting data for legal_threat,
praise, request_for_human and urgent_request.

**A concept as the starting point of `learn` does help** (rule fixed before the run: at least 5 points better with 50 examples and not worse
with 200; passed). Mean F1 over 10 concept and label pairs on ABCD and Banking77, MiniLM fp32, 5 seeds:

| How the first rows to mark are chosen | 50 examples | 200 examples |
|---|---|---|
| by a one-line description of the question | 64.4 | 88.2 |
| **by the ready-made concept** | **77.6** | **91.6** |
| by the concept, its examples also used for training | 75.8 | 90.6 |

- The gain with 50 examples is uneven: 54, 40 and 31 points on three pairs where the description finds almost nothing, between -6 and +7 on the
  other seven (median of all ten about 3).

Long texts, 200 examples, mean F1 on 6 development questions (two of them on long complaints, the first 10,000):

| Way | Mean F1 |
|---|---|
| Granite, 512 tokens | 82.2 |
| **MiniLM, first 128 tokens only (chosen: within 2 points, faster)** | **80.8** |
| MiniLM on all parts, best part | 80.3 |
| MiniLM on all parts, mean | 79.4 |

- Reading the whole text does not solve long complaints. Two more questions on them, against the labels of the data: `learn` 57.9 and 54.2 with 200
  examples, 64.9 and 60.9 with 1,000. The LLM did not answer these two questions, so there is no gap for them.
- int8 against fp32 with `learn`, 3 questions, 200 examples: mean F1 83.9 and 82.9, so int8 loses nothing here.

**`classify`: choose one of several named categories, no examples given.** Percent in the right category, 200 test rows per set, one run,
category names not tuned. Limit fixed before the run: 80% on average. Script: quality/classify_choice.py

| Method | Banking77 (10) | ABCD chats (10) | MASSIVE English (8) | MASSIVE Hebrew (8) | Mean |
|---|---|---|---|---|---|
| **GLiNER2-multi** | 91.0 | 90.0 | 87.5 | 84.0 | **88.1, passed** |
| GLiClass-x-base | 71.5 | 84.0 | 85.0 | 84.5 | 81.3 |
| MiniLM, most similar category name | 87.0 | 75.0 | 81.5 | 69.0 | 78.1 |
| **MiniLM, trained on 20 marked examples per category** | 98.0 | 97.5 | 93.5 | 85.0 | **93.5** |

- Only rows that belong to one of the categories; no "none of these" case, no comparison with an LLM.
- GLiNER2 on ONNX Runtime without Python (the engine of the library), same 800 rows; one 10 s run each for the speed, 16 calls side by side,
  tokenizing not included:

  | | fp32 | int8 |
  |---|---|---|
  | Right category, mean | **88.1%** (same category as Python on 800 of 800) | 84.9% (705 of 800) |
  | Short bank messages / chats | 49 / 22 texts/s | 86 / 38 texts/s |
  | Size of the weights | 1,115 MB | 323 MB |
  | Memory per process, private / shared (about 50 MB is Python) | 539 / 426 MB | 430 / 195 MB |

  100,000 rows take 34 to 76 minutes in fp32 (calculated), so use it after a filter. Raw data: results/classify/
- Yes/no questions without examples do not work: F1 26.5 to 31.5 against 90.9 for the LLM on the same rows. Negation is near chance (50 to 58%).

**`vai.classify` in SQL (2026-12-27)**, GLiNER2 fp32: 800 of 800 rows as the Python original. 10 other categories of CLINC150, 160 texts: 98.1% right.
200 bank messages: 9.3 s, with `max_tokens = 128` 5.1 s (one run each, W). About 500 MB of memory per process and 190 MB per instance.
Raw data: results/udx/classify.txt

Texts that fit no category (120 texts), what helps? One run:

| Way | Outside texts found | Fitting texts still right |
|---|---|---|
| nothing | 0% | 98.1% |
| answers below probability 0.5 / 0.9 are "unknown" | 15% / 62% | 96% / 91% |
| a further category "something else" | 36% | 97.5% |
| a further category "other" | 57% | 92.5% |

- None of them is good. `learn` with a limit of 0.5 finds 80 to 88% (section 4), so use `learn` when many texts fit no category.

**`extract`: weak.** F1 over 8 types (person, place, date and others), 300 short voice commands per language: GLiNER2 54.5 English, 44.9 Hebrew;
GLiNER2.5 44.8 and 32.7. Not checked against a published benchmark, and the data may be harder than customer texts.

**`rerank` improves search clearly.** Belebele, 488 passages, 150 questions per language with one right passage each. MiniLM finds the best 20 passages,
multilingual-reranker-small (int8, one pair per call) puts them into a new order. Limit fixed before the run: at least 5 points on average.

| | English | Hebrew |
|---|---|---|
| nDCG@10, embeddings only | 85.5 | 65.8 |
| **nDCG@10 with rerank** | **96.3** | **82.8** |
| Gain, 95% interval | 10.7 [6.9, 14.8] | 16.9 [12.3, 21.8] |
| Right passage in first place, before / after | 77% / 95% | 54% / 81% |
| Right passage among the 20, the ceiling for rerank | 97.3% | 84.0% |

- **Passed: +13.8 points on average.** Small, clean collection, one run. fp32 not measured. Script: quality/rerank_sample.py

A local 26B LLM (Gemma 4 26B, 4-bit) on W needed 0.45 s per short message, 1.5 s per chat and 3.2 s per long complaint (pilot with 50 rows).

**English, Hebrew and Arabic (2026-12-27).** The same rows in three languages (MASSIVE; Arabic is ar-SA, everyday Gulf Arabic; Belebele). Limits fixed before the run: Arabic at most 5 points below
Hebrew in every test, `classify` at least 80%. minilm = the default model at that time, e5-small = optional in the library then; the choice of e5-small was made on 800 other rows.

| | English minilm / e5-small | Hebrew minilm / e5-small | Arabic minilm / e5-small |
|---|---|---|---|
| Categories, 20 examples each, 200 rows, percent right | 93.5 / 92.0 | 85.0 / 87.5 | **69.5 / 87.5** |
| Yes/no (calendar and reminders), 200 examples, F1 on 450 rows | 87.8 / 90.9 | 77.9 / 82.4 | **68.0 / 78.3** |
| Search, nDCG@10, embeddings only | 85.5 / 97.1 | 65.8 / 87.2 | 68.2 (SQL) / 87.8 |
| Search with rerank | 96.3 / 98.5 | 82.8 / 93.9 | 86.9 (SQL) / 94.9 |
| `classify`, no examples, percent right | 87.5 | 84.0 | 76.5 |

- **minilm fails the limits in Arabic** (categories, yes/no). **e5-small passes them** (0 and 4.1 points below Hebrew) and is better in Hebrew and in search. `classify` misses the 80% in Arabic.
- Python, 32-bit weights, except where SQL is named; minilm in SQL: Arabic categories 69.0. One data set per task, one run.
- Raw data: results/languages/raw.txt

**New default model: e5-small with 8-bit weights (2026-12-27).** Decided after the table above. 8 bit against 32 bit, in Python: categories 92.0 / 86.5 / 88.5 against 92.0 / 87.5 / 87.5
(English / Hebrew / Arabic), search 96.0 / 87.1 / 83.4 against 97.1 / 87.2 / 87.8, lowest cosine 0.985, more than twice as fast.

- **`learn` changed with it.** e5-small puts all texts close together (mean squared distance to the mean 0.17, minilm 0.75). With C = 10 all probabilities crowded around 0.5. Now C = 7.5 / spread,
  chosen on development data only (quality/spread.py): with 5 examples per category, 46.3% of the answers reach 0.5 (before 6.9%); with 20 per category 81.6% do, and 97.5% of those are right.
  Texts outside the topics refused with the limit 0.5: 91.5%, other topics 82.8%. For minilm practically nothing changes. Same probabilities as scikit-learn to 3.0e-8.

The three languages, final version:

| | English | Hebrew | Arabic | Measured |
|---|---|---|---|---|
| Categories, `learn`, 20 examples each, 200 rows, percent right | 91.5 | 87.5 | 88.0 | SQL |
| Yes/no (calendar and reminders), 50 / 200 / 1,000 examples, F1 | 82.2 / 88.5 / 91.7 | 71.3 / 82.4 / 87.6 | 65.8 / **76.7** / 85.8 | Python |
| Search, nDCG@10, `embed` | 96.3 | 87.1 | 83.7 | SQL |
| Search, `embed` and `rerank` | 97.8 | 92.8 | 94.2 | SQL |
| Right passage among the 20 of `embed` | 99.3 | 94.0 | 96.0 | SQL |

- Arabic yes/no with 200 examples is 5.7 points below Hebrew, over our limit of 5; with 1,000 examples 1.8.
- Other sets, categories in SQL: Banking77 97.0, ABCD 99.0. Mean of the five sets 92.6; `classify` 85.8 (91.0, 90.0, 87.5, 84.0, 76.5).

The ten questions again (test B, hosted LLM 89.8), final version, Python:

| Examples | Mean F1 | Behind the LLM (95% interval) | Eight short (LLM 91.1) | Two long (LLM 84.7) | minilm before |
|---|---|---|---|---|---|
| 50 | 76.0 | 13.8 (11.5 to 16.1) | 78.9 | 64.2 | 70.2 |
| 200 | **86.7** | **3.1 (0.9 to 5.3)** | 90.2 | 72.4 | 83.1 |
| 1,000 | **90.4** | **-0.6 (-2.8 to 1.6)** | 93.6 | 77.7 | 88.3 |

- The verdict of test B stays: minilm missed the limit of 5 points with 6.7. This is a second run on the same questions, with a model and a setting chosen on other data.
- Without A1_refund and A4_shipping, where `learn` beats the LLM: 7.3 points behind with 200 examples, 3.3 with 1,000.
- 200 examples chosen at random: 78.2; half by search, half at random: 79.8; chosen in rounds as `suggest` does: 86.7.
- Long complaints with 512 or 128 tokens: no difference (50 / 200 examples: 68.7 / 77.8 and 68.7 / 77.0).
- A concept as the start (10 questions, two data sets, pack 0.2.0): 50 examples 68.4 to 78.7, 200 examples 92.2 to 92.2.
- Values per question: results/languages/ten_questions_e5-small.csv

Speed in Vertica on W, quiet machine, 8-bit weights, one run each (bench/embed_speed.sql):

| | e5-small | minilm |
|---|---|---|
| `embed_rows`, 40,000 texts of 54 bytes | 1,728 texts/s | 1,860 texts/s |
| `embed_rows`, 4,001 texts of 559 bytes (limit 512 / 128 tokens) | 143 texts/s | 172 texts/s |
| `embed`, 3,000 texts | 268 texts/s | 272 texts/s |
| One search text | 23 ms | 20 ms |
| Private memory of the process with all instances | 443 MB | 457 MB |

- **Tests with the final version:** W: `make test`, `make test_sql`, concepts (118 of 120 right, 7 of 7 refunds) pass. E (5 nodes): build, installation and `make test_sql` pass in 95 s; 182 of 200 vectors as the
  reference, lowest cosine 0.998, because of the other processor type.

## 4. Inside Vertica (UDx trial, 2026-12-27)

W, Vertica 26.4.0-0, one node, fenced C++ UDx, ONNX Runtime 1.32.0, multilingual MiniLM-L12-v2, text in and embedding out. Speed: 100,000
generated short texts of about 15 tokens, int8, one run each; real texts are longer, so expect less.

| What | Result | Status |
|---|---|---|
| Same embeddings as the Python original | largest difference 1.2e-7 on 2,000 multilingual texts (fp32, and int8 with one text per batch) | final |
| Transform function, PARTITION BEST, one text per batch | 1,877 texts/s | partial: one run |
| Same, 32 texts per batch | 2,155 texts/s | partial: one run |
| Same, fp32 | 897 texts/s | partial: one run |
| Scalar function (one thread) | 388 texts/s | partial: one run |
| Same code outside Vertica, 16 threads | 2,470 texts/s | partial: one run |
| Text to stored vector, 20,000 texts | 1,568 texts/s with one text per batch, 2,127 with 32 | partial: one run |
| First embed of a session, int8 | 106 to 128 ms (weights in a second file), then 8 to 23 ms per call | final |
| Memory, int8, weights in a second file | 76 MB per process plus 101 MB shared between processes | final |
| 16 threads in one process | 0.9 GB with one shared model, 3.3 GB with one model per instance | final |
| Cancel | 0.01 to 0.06 s (transform), 1 to 2 s (scalar) | final |
| Size of a learned rule | 4.9 KB of text | final |

- Found: int8 embeddings depend on the batch. With 32 texts per batch, 1,999 of 2,000 vectors differ from the result for one text (lowest
  cosine 0.967). So int8 runs with one text per batch.
- Found: a column DEFAULT embed(...) fills new rows on INSERT and COPY, not on UPDATE.
- Found: LOGISTIC_REG does not accept arrays, and refused 200 examples with 384 columns, so `learn` needs its own training code.

The finished functions `vai.embed` and `vai.embed_rows` (2026-12-27), model MiniLM int8, one text per call, at most 128 tokens:

| What | Result | Status |
|---|---|---|
| Same embeddings as the Python original, 200 texts in 14 languages | W: 200 of 200 (int8, fp32, and a second model, e5-small) | final |
| Same on E, int8 | 173 of 200; 27 differ because of the other processor type, lowest cosine 0.995. The program built on E gives 200 of 200 on W | final |
| `embed_rows`, 100,000 short texts of about 60 bytes, 4 languages | 1,951 texts/s on W, vectors computed and not stored | partial: one run, some other load |
| `embed`, 10,000 of the same texts (one thread) | 281 texts/s on W | partial: one run, some other load |
| One search text in a warm session | 11 ms | partial: one run |
| Example: "My parcel never arrived" against the same in German / against "How do I change my password?" | cosine 0.77 / 0.10 | final |
| Uninstall with a table that has DEFAULT vai.embed(...) | stops, names the table, nothing is removed; after DROP DEFAULT it works and the vectors stay | final |

- Found: in Vertica 26.4, `DROP LIBRARY ... CASCADE` drops whole tables that have a column DEFAULT with a function of the library, with their
  rows and without a message. The uninstall script never uses CASCADE.
- Not tested: aarch64, memory with long texts. Raw output: results/udx/library.txt

`vai.learn`, `vai.predict`, `vai.matches`, `vai.suggest` (2026-12-27), yes/no questions, 384 dimensions, int8 vectors:

| What | Result | Status |
|---|---|---|
| Same results as scikit-learn, inside the engine / through SQL (own question, 13,072 rows) | largest difference of a probability 3.5e-9 / 2.2e-7 | final |
| **Whole way in SQL only:** embed, 200 examples chosen with `suggest`, `learn`, `matches`; "money has not arrived", 6,354 test rows | F1 82.8 and 83.3 (2 seeds); Python 83.7 | final |
| Time of that whole run, 13,072 embeddings included | 13 s on W | partial: one run |
| `learn` with 200 / 1,000 examples, cross-validation included | 68 / 487 ms | partial: one run |
| `matches` on 100,000 vectors, rule from a table | 0.35 s | partial: one run |
| `matches` on 100,000 / 1 million / 2 million vectors (2026-12-28, W, one node, not tuned; 20,000 texts repeated, runs 2 to 5 of 5) | 0.38 to 0.39 / 9.7 to 9.9 / 10.9 to 11.1 s; reading the vectors alone 0.04 / 6.3 / 6.8 s | partial: one table each; why 1 million takes more than 10 times as long is not examined |
| `suggest` over 100,000 rows | 0.47 s | partial: one run |
| One rule used on two processor types, 2,000 texts embedded on each | no text changes sides; largest difference of a probability 0.045 | final |
| Size of a rule | 4.7 KB | final |

- The number `cv_f1` that `learn` returns is only a guide: 0.79 and 0.86 where the real value was 0.83.
- Raw output: results/udx/learn.txt

`vai.learn` with several categories, `vai.category` (2026-12-27), int8 vectors, 20 marked examples per category:

| What | Result | Status |
|---|---|---|
| Right category, SQL only: Banking77 (10) / ABCD (10) / MASSIVE English (8) / Hebrew (8) | 97.5 / 97.5 / 93.5 / 84.5%, mean **93.3%** (Python fp32: 93.5) | final |
| 12 other categories of CLINC150, random choice, 922 test texts | 98.0% | final |
| Same choice as scikit-learn, those 12 categories | 1,962 of 1,962 texts, largest difference of a probability 2.6e-7 | final |
| `learn` with 10 x 20 examples, cross-validation included | 1.3 s | partial: one run |
| `category` on 100,000 vectors, 10 categories | 1.0 s | partial: one run |
| Most categories in one rule | 31 with 384 dimensions | final |

Texts that fit none of the 12 categories, if answers below a probability are treated as "unknown" (400 texts from outside the data set's topics, 400 about its
other topics, one run):

| Limit | Fitting texts kept | Right among them | Outside texts refused | Other topics refused |
|---|---|---|---|---|
| 0.4 | 98.3% | 98.7% | 78.0% | 63.0% |
| **0.5** | **96.4%** | **98.9%** | **88.5%** | **79.5%** |
| 0.6 | 93.6% | 98.8% | 94.0% | 88.0% |

- Raw output of the first rows: results/udx/learn_categories.txt

`vai.rerank` (2026-12-27), multilingual-reranker-small, int8, one pair per call, up to 512 tokens:

| What | Result | Status |
|---|---|---|
| nDCG@10, everything in SQL (embed, best 20, rerank), 150 questions per language | English 84.7 to **96.3**, Hebrew 66.2 to **82.1** | final |
| 20 rows, first call of a session / after that | 0.8 s / 0.5 s | final, few runs |
| 20 rows with PARTITION BEST instead of PARTITION BY MOD(HASH(id), 16) | 2.2 s | final, few runs |
| 100 rows | 2.1 to 2.8 s | final, few runs |
| 20 rows on E (2 cores per node), first / after that | 1.4 s / 1.0 s | partial |
| Same scores as Python, 367 pairs | largest difference 5e-10 | final |
| Memory | 181 MB per process, 90 MB per instance | final |
| Its BPE tokenizer against tokenizers 0.23.3 | 0 differences in 859,244 texts | final |

- Raw output: results/udx/rerank.txt

**Rights (W, 2026-12-27):** a normal database user without rights is refused; with the GRANT commands of the README all functions work.

**Fresh installation by the README (W, 2026-12-27):** download 19 s, build 34 s with 8 jobs, `make deploy` 1 s; all tests, the concepts and the quick start pass.

**Example of the README, blog and video (W, 2026-12-27):** `examples/all_functions.sql`, 16 own tickets, tiny on purpose, not a benchmark. Yes/no rule from 18
sentences: 4 of 4 leaving customers found, no false hit. Categories from 20 sentences: 10 of the 12 answers with 0.5 or more are right. `classify`: 13 of the 14 tickets that fit a
category. Raw output: results/udx/all_functions.txt

Eon Mode cluster E (RHEL 8.10, g++ 8.5, Vertica 26.3.0-2), 2026-12-27:

| What | Result | Status |
|---|---|---|
| Runs fenced on all 5 nodes, primary and secondary subcluster | identical vectors on both for 5,000 texts | final |
| Against W, fp32, 2,000 texts | equal to 3.9e-7 | final |
| Against W, int8, one text per batch, 2,000 texts | 75 differ by more than 1e-3, lowest cosine 0.9946; same best search hit for all 1,712 distinct texts, top 10 agrees 99.92% | final |
| Memory of one process, int8, short texts | 142 MB at the peak | final |
| CREATE LIBRARY with the model | 6.2 s (one run), about 300 to 350 MB of disk per node | final |
| Column DEFAULT embed(...) | works with INSERT and COPY | final |

Details: docs/VERTICA_NOTES.md, design: docs/design.md

## 5. Semantic pack

| What | Result | Status |
|---|---|---|
| With the default model e5-small (2026-12-27) | 10 rules; 140 own texts, 20 marked: of the other 120, 118 right and 7 of 7 refunds found | sample |
| Version 0.3.0 (2026-12-27) | adds 16 Hebrew examples about warning letters and phone notifications to two concepts; 1,373 different example texts; not measured on public data |  |
| `scripts/install_concepts.sh` | embeds all examples and learns 10 rules in about 7 s; the same rules on a second run | final |
| Three steps with a concept as start: 140 own texts, 20 marked | the other 120 all right (5 refunds among them) | sample |
| Version 0.2.0 | 10 customer support concepts, English and Hebrew, 1,357 different example texts | final; does not work alone, helps as the start of `learn` (section 3) |
