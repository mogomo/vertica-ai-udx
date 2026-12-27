# Test B protocol: quality without an LLM

Written 2026-12-27, before any model was run on this data. Only label counts, text lengths and a few raw rows had been looked at.
Changes after this point are dated notes at the end, with the reason.

## Question

Does `learn` (text embedding + logistic regression) with 200 labelled examples come within 5 points of the F1 of an LLM that reads
every row, on ordinary questions?

## Data

| Dataset | Text | Rows used | License | Source |
|---|---|---|---|---|
| Banking77 | bank customer questions, one sentence | 13,083 | CC BY 4.0 | github.com/PolyAI-LDN/task-specific-datasets |
| CLINC150 (`data_full`) | short requests to an assistant | 23,700 | CC BY 3.0 | github.com/clinc/oos-eval |
| ABCD 1.1 | shop support chats; we use all customer turns, joined | 10,042 | MIT | github.com/asappresearch/abcd |
| CFPB complaints, archived copy of February 2024 | long complaints, median about 700 characters | 30,000, random | CC0 1.0 | huggingface.co/datasets/BEE-spoke-data/consumer-finance-complaints, revision 088cc73 |
| MASSIVE 1.1, en-US and he-IL | requests to an assistant | 16,521 per language | CC BY 4.0 | github.com/alexa/massive |
| CrossNER (check of the setup) | news and encyclopedia sentences | test sets of 5 domains | MIT | github.com/zliucr/CrossNER |

- The official CFPB file no longer holds the complaint texts (checked 2026-12-27: 20.1 million rows, no text column), so we use a
  public archived copy.
- Exact duplicate texts are removed. For CFPB, rows with the same first 200 characters are removed too, because many complaints are
  copies of a letter template.
- Every text is cut at 4,000 characters, for every method.
- Each dataset is split at random into two halves: a **pool** (examples may be taken from it) and a **test** half. Seed 20261227.
  MASSIVE uses the same split of row ids for both languages.

## Questions

In `quality/questions.py`, with exact text and label mapping: 12 ordinary, 7 rare (all below 2% positive), 6 development, and 3 for
Hebrew, asked on the same rows in English and in Hebrew.

- *Ordinary*: a topic or problem that a support manager would ask for, above 2% positive.
- *Rare or subtle*: below 2% positive. R3 to R6 also need a distinction inside a topic.
- Some labels are ambiguous for a question (for example "transfer timing" for "has not arrived"). Their rows are left out of the pool
  and the test for that question. This removes hard rows for every method, so all scores are a little too high.
- The labels are what we score against, and they have errors. In CFPB the consumer picks the category. `learn` can learn the habits of
  the labels; an LLM that sees only the question cannot. This favours `learn`.

## Development questions

All design choices below marked (dev) are made on the 6 development questions only, then frozen. No result on an ordinary, rare or
Hebrew question may change them.

## `learn`

- Embedding models: `potion-multilingual-128M` (static), `paraphrase-multilingual-MiniLM-L12-v2`, and one stronger small multilingual
  model: `granite-embedding-97m-multilingual-r2` or `multilingual-e5-small` (dev). Token limits: MiniLM 128 (its own setting), the
  other transformers 512, static none. fp32, vectors scaled to length 1. e5 uses its "query: " prefix.
- Classifier: scikit-learn logistic regression. Regularisation C in {1, 10, 100}, class weights none or balanced (dev).
- Threshold, never from test labels: 0.5, or the value with the best F1 in 5-fold cross-validation on the labelled examples (dev).
- Number of examples: 50, 200, 1,000. Seeds: 0 to 4.
- How the examples are found, all from the pool, the label being revealed only for a chosen row:
  - `random`: random rows.
  - `search`: half are the rows most similar to the question text (same embedding model), half are random.
  - `active`: starts with 20 rows (10 by search, 10 random), then rounds of 10 (of 50 above 200 examples): half the rows with a score
    nearest to the threshold 0.5, a quarter with the highest scores, a quarter random.
- If the examples hold only one class, the classifier answers "no" for all rows (F1 = 0). We count how often this happens.
- **Main configuration for the verdict:** `active`, 200 examples, with the embedding model that has the best mean F1 on the
  development questions. The other models and strategies are reported next to it.

## LLM yardstick

- Model: Gemma 4 26B A4B instruct (mixture of experts, about 4B active), Google's own 4-bit file made with quantisation-aware training,
  `google/gemma-4-26B-A4B-it-qat-q4_0-gguf`, revision d1c082be, Apache 2.0, 14.4 GB,
  sha256 3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d.
- Why this one: Qwen4-35B-A3B at 4 bits needs 35 GB of disk and Qwen3.6-35B-A3B needs 18 to 22 GB; the test host could give about
  15 GB. **A stronger LLM, or this one with reasoning switched on, could score higher, so this yardstick may flatter `learn`.**
- Engine: llama.cpp b13731, CPU build from the project's release page. Reasoning off, temperature 0, a grammar that allows only `yes`
  or `no`. The instruction and question come first and are cached; only the message is new for each row.
- Prompt. System: `You read customer messages and answer one question about each message. Answer only yes or no.`
  User: `Question: {question}{hint}\n\nMessage:\n{text}\n\nAnswer:`
  `{hint}` is empty, or ` Answer yes only if this is the main reason for the message.` (dev).
- We also keep the probability of "yes", to report average precision. The verdict uses the plain answer.
- Second run, only if time allows (see below): the same with 8 labelled examples from the pool in the prompt (4 yes, 4 no, seed 0),
  ordinary questions only. For information, not for the verdict.
- Time: a pilot of 50 rows first. If the estimate for the full run is above 3 hours, it is reported before the run starts.

## Test sample for the LLM

Per question, a fixed sample of the test half (seed 20261227), drawn in three groups:

1. up to 150 positive rows;
2. negative rows among the 10% most similar to the question text (MiniLM): 150 for ordinary, Hebrew and development, 300 for rare;
3. the other negative rows: 150, or 300 for rare.

Each row gets the weight (rows in its group in the test half) / (rows sampled from the group). Weighted precision, recall and F1 then
estimate the values at the natural share of positives. All methods are scored on the same sample with the same weights. `learn` is also
scored on the full test half.

## Zero-shot `classify` and `extract`

- `gliner2-multi-v1`, its successor `gliner2.5-multi-v1`, and `gliclass-x-base`. Same questions, same sample. The label is the short text
  in `questions.py`. Threshold 0.5. One label alone, or together with a second label "something else" (dev, per model).
- `extract`: both GLiNER2 models on MASSIVE test partition, English and Hebrew, entity types person, place, business, event, date,
  time, food, currency. Threshold 0.5. Score: micro F1, exact span and type. CrossNER is run as a check of our setup against the published value.

## Negation

`quality/negation.jsonl`: sentence pairs written by us for this test, not public data. Question: "Does the customer say that
there is a problem now?" In each pair one sentence says yes and the other no, and "not" appears on both sides equally often. `learn`:
5-fold cross-validation by pair. LLM and zero-shot models as above. English and Hebrew.

## `matches` (semantic pack)

Train from the concept examples only, with the frozen `learn` settings, no labels from our data. Test on every dataset where a concept
fits a label. The mapping from concepts to labels is added as a note below after reading the definitions of the concepts and before
any score is computed. Concepts without fitting data are listed.

## Metrics and verdict

- Per question: precision, recall, F1, average precision, time per row. Time is for information: other jobs may share the machine.
- 95% intervals: bootstrap over the rows inside each group, 2,000 draws, the same draws for `learn` and the LLM (paired). For `learn` the
  mean over the 5 seeds is used in each draw.
- **Pass:** the mean over the 12 ordinary questions of (F1 of the LLM - F1 of `learn`, main configuration) is at most 5 points. We
  also give the interval, and say "not certain" if it includes 5.
- A question passes alone if its own difference is at most 5 points. We list each one.
- Rare questions, Hebrew and negation have no limit. They are reported in full.

## Notes added later

**2026-12-27, before any score: concepts and labels for `matches`.** Pack version: `cat pack/concepts/*.jsonl | shasum -a 256` =
0638a6e35ad55e14df98273ae9525236bd5d01da3ea20f067445ef17e2ab2022. The exact mapping is in `quality/matches_map.py`.

- Two or more datasets: account_access_problem, delivery_problem, payment_complaint, product_defect, refund_request.
- One dataset, and it depends on an undecided border (closing an account without a reason): churn_threat on Banking77. Reported apart.
  The same for delivery_problem on CLINC150 (lost luggage).
- No fitting data: legal_threat, praise, request_for_human, urgent_request.
- Training uses all example lines of the concept's own file, in both languages, with the borrowed negatives. Files are never mixed, so
  no text is in both the training and the validation part because of the borrowing.
- Scored on the full test half. For comparison: `learn` with 200 random examples from the pool on the same labels.

**2026-12-27, before any `matches` score: three concept borders were decided, the pack gets a new version.** No `matches` test was run on
the first version. The checksum of the new version is added below before the run.

- A customer who was charged twice for the same thing is a refund request too, and stays a payment complaint. Mapping changed:
  `transaction_charged_twice` (Banking77) is now positive for refund_request; it was ignored. It was already positive for payment_complaint.
- A login that fails because of a crash or fault is an access problem and a product defect. No label in our data separates this case:
  the ABCD login labels are about forgotten names, passwords and lost codes. Mapping unchanged.
- "Pay by Friday or I sue" is urgent and stays a legal threat. We have no fitting data for either concept. Mapping unchanged.

**2026-12-27, pack version 2.** `cat pack/concepts/*.jsonl | shasum -a 256` =
51725bced15b01987ccfcae0a621f0197cf3cd61868cd1ebb62e24e47076bd3e. This is the version that is tested. Borrowed lines can now be positive too;
the label is read from the line itself. In this version a question whether a double charge happened, or a pending double entry, is negative
for refund_request and payment_complaint. The Banking77 label `transaction_charged_twice` mixes real double charges with such questions,
so results that use it are partly unfair to the concept.

**2026-12-27, after the time pilot and before any LLM score.** The pilot (50 rows, machine otherwise quiet) took 0.45 s per short row, 1.5 s
per ABCD chat and 3.2 s per CFPB complaint. To save time, the choice between the two LLM prompts uses 150 rows per development question (50 from
each group), not 450. Order of the main run: ordinary, rare, Hebrew. The pilot used random test rows of three development questions; its
answers were not scored.

**2026-12-27, the LLM yardstick is replaced, before any answer of the new one exists.**

- New yardstick: a hosted LLM. The local Gemma 4 run is stopped.
- Reason: the project owner wants to save the 9 to 12 hours of the local run. The hosted model gets these public datasets only.
- Gemma results seen so far: none. Only the 50-row time pilot had run; its times and token counts were read, its answers were not scored or
  looked at. They are kept as `llm_pilot_gemma_partial.jsonl`. The choice between the two prompts had not been made.
- Prompt: the same question text, and the second sentence `Answer yes only if this is the main reason for the message.` There is no
  development run for the new yardstick, so this is decided without data: every text in these datasets has exactly one category, and the
  sentence tells the judge so. The negation test uses the question without this sentence.
- Differences that matter when reading the result:
  - It is probably stronger than an LLM that runs on a customer's server, so the 5-point limit is harder to pass.
  - A judge reads the rows of one question in batches of up to 150, not one row per call. It can compare rows, and about a third of the
    sampled rows are positive, far more than in the full data. No probability is available, so no average precision for the LLM, and its
    time per row cannot be compared.
  - A hosted model cannot be reproduced exactly.
  - The concept examples in `pack/` and the sentences of the negation test were written with the same model family. For the negation test
    the LLM score is therefore weak evidence.
- The judge sees neutral question numbers, random row ids and shuffled rows. The key with the labels stays on the test host.
- Unchanged: the limit, the questions, the test rows and weights, the metrics, the seeds, `learn`, the zero-shot models, `matches`.

**2026-12-27, smaller scope, before any answer of the yardstick is scored and before any `learn` result was seen.** The project owner asked
for smaller tests: a sample first, nothing obvious. Chosen without any result:

- Kept: ordinary q01 to q08 (Banking77 and ABCD), q09 F1_debt and q10 F2_mortgage (long complaints); rare q13 R1_charged_twice, q15
  R3_competitor, q19 R7_report_fraud; the language pair q20 / q23 (H1_calendar in English / Hebrew); negation q26.
  Dropped: F3_bank_account, F4_credit_card, R2_close_account, R4_mystery_fee, R5_harassment, R6_bank_closed, H2 and H3.
- **The limit is now decided by the mean over 10 ordinary questions, not 12.** The limit itself stays at 5 points.
- `learn`: 200 examples first, with the static model and MiniLM, all three ways to find examples, 5 seeds. The main model for the verdict is the
  better of these two on the development questions. 50 and 1,000 examples, and the stronger embedding model, follow only for the main way
  and only if they can change a decision. They cannot change the verdict of the main configuration; they are reported next to it.
- Zero-shot: about 210 rows per kept question (70 from each group, a part of the same sample). `extract`: 300 random rows of the MASSIVE test
  partition, the same rows in English and Hebrew. The CrossNER check of the setup is dropped.

**2026-12-27, before scoring: q05 is judged twice.** The first judge of q05 (A1_refund) reported using a rule about double charges that is not
in its question. All of q05 was judged again; the second run counts. The first run is scored later as a sensitivity check only. The
judges ran in the same project environment, so it cannot be excluded that others had background information; q05 is the only case reported.

**2026-12-27, before scoring: a caveat for q23 (Hebrew calendar question).** The q23 judge read the Hebrew word for "alert" as a timed
reminder and said yes in a few dozen messages; the q20 judge said no to plain alarm requests in English. If the word is the translation of
"alarm" in this dataset, the Hebrew LLM score drops because of the wording of the question, not the language. Answers are not
changed; the number of messages is reported with the result.

**2026-12-27, before scoring: what the judges could see.** The second q05 judge reports that the text it was started with included the project
user's notes on how to treat some messages (double charges, login crashes, threats to sue), and that it did not apply them. All judges
were started in the same way, so we assume that all of them could see these notes. None saw labels. Only q05 (refunds) and q13 (charged
twice) touch the subject of the notes. The F1 of both q05 runs is reported.

**2026-12-27, before scoring: a sample for q09 and q10.** To save time the yardstick reads only batch_01 to batch_04 of these two questions
(the rows were shuffled, so this is a random part: 214 and 183 rows). Every method is scored on exactly these rows. The weights are
computed again from the rows that are left in each group. If the 5-point decision depends on these two questions, the other batches are added.

**2026-12-27, before scoring: one extra check.** The library will use int8 embeddings with one text per batch, because int8 results change with the
batch. The verdict uses fp32. `learn` is run again with int8 MiniLM embeddings, one text per batch, on two or three questions, to see
whether F1 changes.

**2026-12-27, after the verdict on the 10 ordinary questions (fail, gap 6.7 points).** Extra runs, for information only, they do not change the
verdict: 50 and 1,000 examples with MiniLM, and 50, 200 and 1,000 examples with the stronger model granite-embedding-97m-multilingual-r2.
Reason: the loss is largest on long complaints, and MiniLM reads only the first 128 word pieces. granite is taken without a comparison with e5,
because its model card reports better scores in the same size class. The classifier settings stay as frozen.

**2026-12-27, after the verdict (FAILED, final): exploratory runs on long texts, and one confirmation.**

- Four ways to treat long texts, with 200 examples and the frozen classifier settings: MiniLM on the first 128 word pieces (as in the verdict);
  granite with 512; MiniLM on parts of 126 word pieces, mean of the part vectors; the same, but the part most similar to the question.
  The way with the best mean F1 over the 6 development questions is frozen.
- Confirmation: the frozen way is then scored on q11 F3_bank_account and q12 F4_credit_card, which were dropped from the verdict and are
  not scored by any method yet. The yardstick reads batch_01 to batch_04 of each. This is the honest check for long texts.
- q09 and q10 stay samples; the other batches are not judged.
- Everything after the verdict is exploratory, except this confirmation.

**2026-12-27, Hebrew caveat for q23, explained by a native speaker.** The word in question means a notification or reminder on a phone, an advance
notice, or a formal warning. It is not the usual word for an alarm clock. The judge's reading as a reminder is therefore sound; where the
dataset uses the word for "alarm", the translation of the dataset is the problem. The score is reported with and without the messages that
contain this word. (Seen when this was written: the scores of q20 and q23.) There will be no Gemma run; its model file is deleted.

**2026-12-27, before any long-text result was seen: price counts in the choice.** The speed test showed that granite is usable only as fp32 and is
slower than MiniLM. Rule: if a way with MiniLM is within 2 points of granite (mean F1 over the 6 development questions), MiniLM is taken.
Between the MiniLM ways the best mean F1 decides. The number of parts and word pieces per text is reported next to the F1.
To save time, the choice between the four ways uses the first 10,000 of the 30,000 complaints (they are in random order), the same rows for all four.

**2026-12-27, before the run: does a concept help as the starting point of `learn`?** This decides whether the concept pack stays in version 1.
Seen when this was written: the `matches` scores, not this comparison.

- Pairs: the 10 concept and label pairs on ABCD and Banking77 without an undecided border. churn_threat on Banking77 is reported apart.
- Base: the active search as before. The first 20 rows are the 10 most similar to a text that describes the question, and 10 random ones. The
  text is the `definition` line of the concept, so that all ways have the same description.
- (a) The first 10 rows are the ones with the highest score of the concept rule (trained on the concept examples), and 10 random ones. Then the
  same rounds. The concept examples are not in the training set.
- (b) As (a), and the concept examples stay in the training set. A concept example weighs 0.1 of a marked row; each group is balanced
  between yes and no by itself. The weight is fixed here and not tuned.
- MiniLM fp32, 50 and 200 marked rows, 5 seeds, frozen classifier settings, F1 on the full test half.
- Rule, fixed by the project: the pack stays in version 1 only if (a) or (b) is at least 5 points better at 50 rows, on average over the 10 pairs,
  and not worse at 200 (mean difference not below 0). Otherwise it leaves version 1. The concepts are not changed.

**2026-12-27, the confirmation on q11 and q12 was planned and NOT run.** The frozen way for long texts is plain MiniLM on the first 128 word
pieces, the same as in the verdict. The gap on long complaints is then predictable from q09 and q10 and changes no decision, so no yardstick
answers were made. The `learn` scores on the two questions (F1 57.9 and 54.2 at 200 examples) had been seen when the confirmation was
cancelled. The result for long texts is therefore not confirmed on new questions.
