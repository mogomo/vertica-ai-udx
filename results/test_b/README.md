# Test B: quality without an LLM

2026-12-27. Protocol, with every change and its reason: [PROTOCOL.md](PROTOCOL.md). Scripts: `quality/`.

## Verdict: FAILED, narrowly

Agreed limit: with 200 examples, the F1 of `learn` is at most 5 points below an LLM that reads every row, on ordinary questions.
**Measured: 6.7 points below** (95% interval 4.7 to 8.9). The settings were fixed on other questions before scoring.

`learn` = MiniLM embeddings (`paraphrase-multilingual-MiniLM-L12-v2`, fp32, first 128 word pieces) + logistic regression, 200 examples found by active
search, mean of 5 seeds. LLM = a strong hosted LLM without examples. P / R / F1 in percent.

| Question | LLM P/R/F1 | `learn`, MiniLM P/R/F1 (spread) | `learn`, static model P/R/F1 (spread) | Gap LLM - MiniLM, 95% | Within 5 |
|---|---|---|---|---|---|
| q01 fee | 97.5/93.3/95.4 | 96.1/86.3/90.9 (1.0) | 92.7/85.3/88.8 (2.2) | 4.5 [2.2, 6.9] | yes |
| q02 failed payment | 85.9/98.0/91.5 | 93.0/64.8/76.1 (3.0) | 83.5/70.7/76.5 (2.1) | 15.4 [5.7, 24.2] | no |
| q03 money not arrived | 92.2/96.7/94.4 | 91.0/75.9/82.7 (1.5) | 88.8/76.4/82.0 (2.1) | 11.7 [5.3, 17.4] | no |
| q04 unknown payment | 100/96.7/98.3 | 83.8/89.5/86.5 (3.8) | 73.5/68.3/70.6 (4.7) | 11.8 [6.9, 16.9] | no |
| q05 refund | 63.8/97.3/77.1 | 96.6/87.9/92.0 (1.1) | 94.7/79.6/86.4 (1.6) | -14.9 [-22.6, -7.6] | yes |
| q06 login | 98.9/97.3/98.1 | 89.2/96.7/92.8 (2.5) | 94.9/95.3/95.1 (1.1) | 5.4 [0.8, 11.3] | no |
| q07 website problem | 100/100/100 | 99.6/96.5/98.1 (0.4) | 100/96.7/98.3 (0.3) | 1.9 [0.7, 3.6] | yes |
| q08 shipping | 69.0/79.3/73.8 | 85.8/78.0/81.6 (1.1) | 83.3/62.3/71.2 (3.4) | -7.8 [-14.5, -1.2] | yes |
| q09 debt collection, sample | 80.9/78.1/79.5 | 74.6/48.8/58.5 (1.3) | 84.3/39.7/52.7 (8.5) | 20.9 [10.5, 31.1] | no |
| q10 mortgage, sample | 86.6/93.4/89.9 | 73.1/71.5/71.5 (7.6) | 71.2/63.3/67.0 (1.7) | 18.4 [11.1, 26.5] | no |
| **Mean F1** | **89.8** | **83.1** | **78.9** | **6.7 [4.7, 8.9]** | 4 of 10 |

How to read it:

- Short messages and chats (q01 to q08): mean gap 3.5. Long complaints (q09, q10): about 20.
- q05 and q08 flatter `learn`. It learns the labelling habits of the data; the LLM sees no examples. Without these two the gap is about 11.
- The interval covers the choice of rows, not the choice of questions. The gaps go from -15 to +21, so ten other questions could give a mean on
  either side of 5.
- With 200 random examples the gap is 16.7, with half search and half random 13.6. The way the examples are found matters most.

## The active search, exactly

The user marks 200 rows, yes or no, in 19 steps. For each row the user sees only the text.

1. First step, 20 rows: the 10 rows most similar to the question text, and 10 random rows.
2. Train: logistic regression on the marked rows, C = 10, the two classes balanced. Score all rows that are not marked.
3. Next step, 10 rows: 5 with a score nearest to 0.5, 2 with the highest scores, 3 random. While all marks are the same (only yes or only no): the next 5
   by similarity and 5 random.
4. Repeat 2 and 3: 18 rounds give 200 rows. Above 200 the rounds have 50 rows (25 / 12 / 13), 16 rounds give 1,000.
5. A row is a match if its score is at least 0.5.

On the ordinary questions 77 to 102 of the 200 marked rows were positive, against 11 to 25 with random rows (means over 5 seeds).

In SQL: yes, one query can return the next 10 rows. It scores the unmarked rows with the current model and joins three parts with
`UNION ALL`, each in parentheses with its own `ORDER BY` and `LIMIT`: `ORDER BY ABS(p - 0.5) LIMIT 5`, `ORDER BY p DESC LIMIT 2`, `ORDER BY RANDOM() LIMIT 3`.
A row can come up in two parts, so remove duplicates and fill up with random rows. The 26.4 documentation describes this syntax. We have not run
this query in Vertica. Training needs `learn` itself.

## After the verdict (exploratory, it changes nothing above)

MiniLM fp32 with active search, 200 examples, if nothing else is said. F1 in percent.

- **Number of examples**, mean of the 10 questions: 50 examples 70.2; 200: 83.1; **1,000: 88.3, gap 1.4 points [-0.8, 3.7]**.
- **Rare questions** (below 2% positive): charged twice 97.0 (LLM 98.4), competitor's price 93.1 (99.3), report fraud 91.6 (100). With 200
  random examples: 74, 38, 59.
- **Hebrew**, one question on the same messages: `learn` 77.9 (English 87.8), static model 80.3 (88.4), LLM 89.5 (95.1). 39 of the 450 Hebrew
  messages contain a word that means notification or reminder; in 33 of them the English text says "alarm". Without the 39: LLM 94.8, `learn` 78.0.
- **Negation**, our own sentence pairs, share correct in English (80) / Hebrew (40): MiniLM 94.5 / 92.5, static model 56 / 52 (chance),
  LLM 100 / 100 (weak evidence, see the protocol).
- **int8, one text per batch**, against fp32, 3 questions, full test half: 83.9 and 82.9. No loss seen. The file was `model_qint8_avx512_vnni.onnx` of
  the model's own page; another int8 file was not tested here.

**Long texts.** Chosen on the 6 development questions, two of them on complaints. Not confirmed on new questions (see the protocol).

| Way | Mean F1 | Model runs per complaint | Tokens read per complaint, mean |
|---|---|---|---|
| MiniLM, first 128 tokens (chosen: within 2 points of granite) | 80.8 | 1 | 111 of 255 |
| MiniLM, all parts, most similar part | 80.3 | 2.5 | all 255 |
| MiniLM, all parts, mean | 79.4 | 2.5 | all 255 |
| granite 97M, 512 tokens | 82.2 | 1 | 208 of 223 |

67% of the complaints are longer than 128 tokens. Reading more of the text does not close the gap on complaints.

**Zero-shot `classify`: not usable for these questions.** About 210 rows per question, one label against "something else", threshold 0.5. LLM on the
same rows: 90.9.

| Question | gliner2-multi-v1 | gliner2.5-multi-v1 | gliclass-x-base |
|---|---|---|---|
| q01 to q10, mean | 28.2 | 26.5 | 31.5 |
| best / worst of the ten | 57.4 / 12.7 | 61.2 / 11.8 | 66.4 / 0 |
| rare, mean of 3 | 28.3 | 31.5 | 23.4 |
| calendar, English / Hebrew | 64.2 / 54.8 | 55.7 / 53.7 | 33.1 / 44.4 |
| negation, share correct, English / Hebrew | 52.5 / 50.0 | 55.0 / 57.5 | 50.0 / 50.0 |

This is one yes/no label at a time. Choosing one of several clear labels was not tested and may work better.

**`extract`**, MASSIVE, the same 300 messages in both languages, 8 entity types, exact span and type, micro P / R / F1:

| Model | English (161 entities) | Hebrew (158) |
|---|---|---|
| gliner2-multi-v1 | 44.5 / 70.2 / 54.5 | 38.5 / 53.8 / 44.9 |
| gliner2.5-multi-v1 | 32.6 / 71.4 / 44.8 | 26.1 / 43.7 / 32.7 |

Dates are best (72 and 76 in English). Many errors are false finds. MASSIVE marks only what matters for its own commands, so some of these
may be correct entities. The setup was not checked against a published benchmark.

**Ready-made concepts (`matches`, pack version 2): not usable alone.** Trained on the concept examples only; in brackets `learn` with 200 random
examples on the same labels:

| Concept | ABCD | Banking77 | CLINC150 |
|---|---|---|---|
| payment_complaint | 53 (68) | 76 (87) | |
| account_access_problem | 66 (93) | 18 (55) | 23 (75) |
| product_defect | 54 (85) | 12 (61) | |
| refund_request | 29 (75) | 19 (86) | |
| delivery_problem | 14 (75) | 12 (58) | 18 (78), border case |
| churn_threat | | 12 (96), border case | |

No fitting data: legal_threat, praise, request_for_human, urgent_request. Banking77 "charged twice" mixes real double charges with
questions, which is partly unfair to refund_request and payment_complaint.

**A concept as the starting point of `learn`: helps, the pack stays in version 1** (rule fixed before the run). Mean of 10 concept and label pairs:

| First rows chosen by | 50 examples | 200 examples |
|---|---|---|
| the one-line definition | 64.4 | 88.2 |
| (a) the concept | 77.6 (+13.2 [2.1, 25.5]) | 91.6 (+3.4 [0.4, 7.5]) |
| (b) the concept, its examples also in training | 75.8 (+11.3) | 90.6 (+2.4) |

The gain is uneven: 54, 40 and 31 points on three pairs, between -6 and +7 on the other seven (median of all ten about 3).

## Limits of this test

- q09 and q10 are samples (214 and 183 rows). The other questions have 450 rows, the rare ones 669 to 695.
- The judges of the LLM read rows in batches, and ran in the project's own environment. We assume that all of them could see some project notes about
  double charges, login crashes and threats to sue; none saw labels. Only q05 and q13 (charged twice) touch these notes. The first judge of q05
  reported using such a rule, so q05 was judged again: F1 71.6 in the first run, 77.1 in the second, 8 of 450 answers differ.
- A hosted model cannot be reproduced exactly. A stronger LLM, or one with examples, could score higher.
- The labels of the data have errors and habits. Rows with ambiguous labels were left out for all methods.
- Speed was not measured here, because the machine was shared.

## Files

`per_question.csv` (all methods, P / R / F1, intervals; `@210` = the smaller sample), `verdict.json`, `negation.csv`, `hebrew_word.json`, `raw/` (one line per
run or row, versions in `raw/pip_freeze.txt`).

| Model or data | Source | Revision or version | License |
|---|---|---|---|
| paraphrase-multilingual-MiniLM-L12-v2 | huggingface.co/sentence-transformers | e8f8c211 | Apache 2.0 |
| potion-multilingual-128M | huggingface.co/minishlab | 73908c34 | MIT |
| granite-embedding-97m-multilingual-r2 | huggingface.co/ibm-granite | d0638e6c | Apache 2.0 |
| gliner2-multi-v1 / gliner2.5-multi-v1 | huggingface.co/fastino | ce747d79 / 7b005274 | Apache 2.0 |
| gliclass-x-base | huggingface.co/knowledgator | 4599a431 | Apache 2.0 |
| Data sets | see PROTOCOL.md | | CC BY 4.0, CC BY 3.0, MIT, CC0 |
