# GLiNER2 classification without Python

Model: `fastino/gliner2-multi-v1`, revision ce747d79, Apache-2.0. Only the encoder and the classification head are used. Numbers: `results/classify`.

## The ONNX model

`export.py` writes `model.onnx` (2 MB) and `model.onnx.data` (1,114 MB, the weights, mapped into memory). ONNX opset 18.
Users need no export: `scripts/get_models.sh classify` downloads both files from a release of this repository. With `--from=DIR` it takes them from `DIR/classify`.
The checksums are in that script.
Tools: torch 2.16.0, onnxscript 0.7.2, gliner2 2.2.2, transformers 5.27.1, onnxruntime 1.32.0.

| | Name | Type and shape | Content |
|---|---|---|---|
| Input | `input_ids` | int64 [1, tokens] | one text per call, no padding, no mask |
| Input | `label_positions` | int64 [categories] | index of the `[L]` token of each category in `input_ids`; at least 2 categories |
| Output | `scores` | float [categories] | same order; the largest is the answer; softmax gives a share per category |

## How the input is built

`(` `[P]` task `(` `[L]` category 1 `[L]` category 2 ... `)` `)` `[SEP_TEXT]` word word word ...

1. No start or end token (`[CLS]`, `[SEP]`).
2. `[P]` = 250104, `[L]` = 250108, `[SEP_TEXT]` = 250103. These three go in as ids. Never encode them together with other text.
3. Every other piece is encoded **alone**, without special tokens, and the ids are put one after the other: `(`, the task, `(`, each category
   (one piece, also when it has several words), `)`, `)`, each word of the text.
4. The task name is a free word. The test used `answer`. The task and the categories keep their upper and lower case.
5. The text: invalid UTF-8 becomes U+FFFD. If the text does not end with `.`, `!` or `?`, a `.` is added; an empty text becomes `.`.
6. The text is cut into words. At each position the first rule that fits wins; spaces are skipped:
   - `http://`, `https://` or `www.` and everything up to the next space;
   - an email address: `[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}`, any case;
   - `@` and `[a-z0-9_]+`, any case;
   - a word: letters, digits, `_`, combining marks, U+200C, U+200D; also with single hyphens inside;
   - any other single character.
7. Each word is lowercased, then encoded.

`classify_input.h/.cpp` does this with `src/tokenizer`. `Prefix()` depends only on the categories: build it once per query, then call `AddText()` per row.
The word characters are in `word_ranges.inc`, made by `gen_word_ranges.py`. These files are in `src/classify`.

## Limits

- The model and the Python package set no length limit. Time and memory grow faster than the length. Use `max_tokens` of `AddText()`. It cuts the end of the text.
- The longest test row had 333 tokens, categories included. Quality on longer texts was not tested.
- A category that contains `[L]`, `[P]`, `[SEP_TEXT]` or another special token in square brackets would be read as that token. `vai.classify` refuses such names.
- Greek: a capital sigma next to a combining mark or a letter of another script can get the wrong lowercase form. Normal Greek words are right.

## Files

In this folder: `dump_rows.py`, `check_input.py` (ids against Python), `input_cli.cpp` (its helper), `eval_python.py`, `eval_onnx.py`, `compare.py`, `int8.py`, `bench_onnx.py`.
Usage is at the top of each file.
