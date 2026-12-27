# classify with ONNX Runtime alone

Measured on 2026-12-27. Workstation, Intel Core Ultra 7 165H, 61 GB RAM, ONNX Runtime 1.32.0. Model `fastino/gliner2-multi-v1`.
Question: can GLiNER2 choose one of several named categories without Python? **Yes, in fp32.** The simple int8 versions lose more than the 2 points allowed.

## Accuracy, 4 x 200 rows

Rows and category names from `quality/classify_choice.py`, unchanged. One text per call.

| | Python | ONNX fp32 | ONNX int8 | int8, word table and head in fp32 |
|---|---|---|---|---|
| Banking, 10 categories | 91.0% | 91.0% | 85.5% | 86.0% |
| ABCD, 10 categories | 90.0% | 90.0% | 85.0% | 84.5% |
| MASSIVE English, 8 categories | 87.5% | 87.5% | 88.5% | 87.5% |
| MASSIVE Hebrew, 8 categories | 84.0% | 84.0% | 80.5% | 80.0% |
| **Average** | **88.1%** | **88.1%** | **84.9%** | **84.5%** |
| Same category as Python | | 800 of 800 | 705 of 800 | 695 of 800 |
| Largest difference of a confidence (0 to 1) | | 0.000013 | 0.85 | 0.80 |
| Size of the weights | 1,228 MB (all parts) | 1,114 MB | 323 MB | 899 MB |

int8 is dynamic, per channel (`tools/classify/int8.py`). Only these two versions were tried. Static or 8-bit block quantization was not.

## Input built in C++

The C++ builder with `src/tokenizer` gave the same ids as Python for all 800 rows, 47 hand-made texts, every assigned Unicode character (155,062) and 20,000
random mixes without Greek capital sigma. With it, in random mixes of scripts, 1,442 of 20,000 differed. Reference: `tokenizer.json` as shipped. transformers 5
treats a few invisible characters (such as U+200D) in another way; that changed none of the 800 rows.

## Speed

One run of 10 s each, one session, 16 calls side by side with one thread each, exclusive CPU lock. Tokenizing not included. 10 categories.

| Rows | Mean tokens, categories included | fp32 | int8 |
|---|---|---|---|
| Banking | 81 | 49 texts/s | 86 texts/s |
| ABCD | 164 | 22 texts/s | 38 texts/s |

At the fp32 rate (arithmetic) 100,000 rows take about 34 minutes (Banking) or 76 minutes (ABCD): for use after a filter, not for a full scan of a big table.

## Memory

Two processes with the same files, 100 rows each, the longest 333 tokens. MB per process, a Python process (about 50 MB) included.

| | Private | Shared | Resident |
|---|---|---|---|
| fp32 | 539 | 426 | 965 |
| int8 | 430 | 195 | 625 |

## Files

`compare.json`, `speed.jsonl`, `memory.jsonl`, `inputs_check.json`. How to repeat and the input format: `tools/classify/README.md`.
