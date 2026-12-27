# The tokenizer

`src/tokenizer` turns text into the token ids of a model. The ids must be the same as in the Hugging Face
`tokenizers` package, because the models were trained with them. A wrong id gives a worse embedding and no error.

The reference is **tokenizers 0.23.3**: transformers 5.27.1 and sentence-transformers 6.3.0 use this version range
(`>=0.23.1,<0.24`).

## Use

```cpp
#include "tokenizer.h"

std::string error;
auto tokenizer = vai::Tokenizer::Load("model.tok", &error);   // or tokenizer.json; null on error
vai::Encoding e;                                              // reuse it for many texts
tokenizer->Encode(text, size, 128, true, &e, &error);         // e.ids, e.type_ids
tokenizer->EncodePair(query, n, passage, m, 512, true, &e, &error);
```

- No Vertica includes, no dependencies. Nothing throws or aborts; errors come back as `false` or null with a message.
- A loaded tokenizer never changes. Many threads may use it at the same time, each with its own `Encoding`.
- The token limit includes the special tokens. Work stops when the limit is reached, so a long text with a small limit
  is cheap. In a script without spaces, more of the text is normalized first.
- Padding and the attention mask are the caller's work. `TokenId("<pad>")` or `TokenId("[PAD]")` gives the padding id.
- `Load` ignores the truncation and padding settings inside `tokenizer.json`.

**Static models (potion):** call `Encode` with `add_special = false`, then remove `unk_id()` from the result. That is what
model2vec does. With a maximum length, model2vec also cuts the text by characters first; see its source.
`potion-base-8M` and `potion-base-2M` even have wrong special token ids in their file (101 and 102, taken from BERT).

### Compiled files

```
make -C tests/tokenizer
tests/tokenizer/build/tok_cli compile tokenizer.json model.tok
```

A compiled file is mapped read-only, so all processes on a host share one copy in memory. Loading `tokenizer.json`
directly also works, but each process then builds its own copy.

- Replace a compiled file by rename. Changing it in place can crash the processes that use it.
- A checksum finds damaged files. It is no protection against a manipulated file, but all positions read from the file
  are checked, so bad content gives wrong ids and not a crash.
- The format is for little-endian machines (x86_64, aarch64) and has a version number. After a change of the format,
  compile again.

## Why our own code

| Option | License | Why not |
|---|---|---|
| sentencepiece | Apache-2.0 | Other ids, see below. No WordPiece. Does not read `tokenizer.json`, and the potion models have no SentencePiece file |
| onnxruntime-extensions | MIT | A large library of ONNX operators, much more than we need. Not tested |
| tokenizers-cpp | Apache-2.0 | Needs Rust to build |
| Own code | MIT | About 1,700 lines of C++ to maintain, plus generated tables |

We measured the sentencepiece library 0.2.3 against the reference on 100,299 texts with multilingual-e5-small. 11,447 texts
got other ids: 11,368 only because the package keeps a token for a space at the end, 29 because the two normalize
differently, 50 for other reasons that we did not study. The normalization difference is in the package: it looks up the
shortest match in the character map, SentencePiece the longest
([issue 2334](https://github.com/huggingface/tokenizers/issues/2334)). We copy the package.

**Reading `tokenizer.json` directly** is worth it: one format serves all our models, there is no conversion step in
Python, and the file states the whole pipeline. The cost is a JSON reader of about 200 lines.

## What is supported

| Part | Supported |
|---|---|
| Model | Unigram, WordPiece, BPE with `byte_fallback` and Metaspace (Gemma, mmBERT) |
| Normalizer | Precompiled, BertNormalizer, Strip, Sequence, Replace of ` {2,}`, of `\s+`, or of one ASCII punctuation character; for BPE also of a space by U+2581 |
| Pre-tokenizer | BertPreTokenizer; Metaspace (`always` or `never`), alone or after WhitespaceSplit |
| Added tokens | `lstrip`, `rstrip`, `normalized` |
| Post-processor | TemplateProcessing |

Everything else (byte-level BPE as in GPT-2, `single_word`, the regex objects in files written by tokenizers 1.0) is **refused
when the file is loaded**. If you add something, keep that rule: refuse, never approximate.

## How it works

1. `compile.cpp` reads the JSON and writes the compiled form (`format.h`): settings, the character map, the
   vocabulary as a double-array trie, the scores, or for BPE a hash table of the merges.
2. `tokenizer.cpp` cuts out the added tokens, normalizes the text between them, splits it into words and looks up the
   words. Unigram finds the path with the best total score; WordPiece takes the longest token each time.
3. `unicode.cpp` has the character properties. `gen_unicode_tables.py` makes its tables by asking the reference package
   about every code point, because the package mixes several Unicode versions.

Details that look strange but are needed for equal ids:

- Vocabulary scores are parsed with the rounding of `serde_json`, not to the nearest double.
- Character map lookups use grapheme clusters shorter than 6 bytes, and take the shortest match.
- Scores are summed from the start of the word (or of the text, for potion) in double precision. Another order of
  additions could change a tie.
- Long texts are processed in chunks of about 4 KB, cut before a space between two letters. The compiler checks that
  this is exact for the model, and switches it off if not.

Bad input: bytes that are not valid UTF-8 become U+FFFD, as with Python's `errors="replace"`. NUL bytes and control
characters are ordinary input. Texts over 1 GB are refused. Time grows linearly with the text. The worst case for memory is
a long word that never has a single best cut before its end, such as 32 MB of the letter `a` with a Unigram model: about 30
bytes per byte of text. Callers that must save memory should cut the text before.

## Tests

```
cd tests/tokenizer
make test                     # no network; also with -fsanitize=address,undefined
python3 make_corpus.py corpus                                          # downloads public texts
python3 exact_test.py build/tok_cli corpus out.json .../tokenizer.json # compares with the package
python3 speed.py build/tok_cli corpus speed.json .../tokenizer.json
```

`gen_golden.py` writes the expected ids for the unit tests, `golden.inc`.

### Results, 2026-12-27

**Same ids as tokenizers 0.23.3: no difference in any test, for all 11 Unigram and WordPiece tokenizers.** For each tokenizer:

| Set | Texts |
|---|---|
| Public texts, full length and cut to 128 tokens | 200,598, twice |
| Every Unicode code point, in 4 contexts | 278,016 |
| Random Unicode with special tokens, full length and cut to 9 tokens | 200,000, twice |
| Texts with damaged bytes | 50,000 |
| Long texts, full length and cut to 512 tokens | 16, twice |
| Pairs, full length and cut to 33 and 64 tokens | 30,000, three times |

All 11 ran on aarch64. On x86_64 the final code ran for paraphrase-multilingual-MiniLM-L12-v2, multilingual-e5-small,
potion-multilingual-128M and bert-base-uncased.

Tokenizers: paraphrase-multilingual-MiniLM-L12-v2, multilingual-e5-small, mmarco-mMiniLMv2-L12-H384-v1,
potion-multilingual-128M, gliner2-base-v1 (Unigram); bert-base-uncased, bert-base-cased, bert-base-multilingual-cased,
ms-marco-MiniLM-L6-v2, potion-base-8M, potion-base-32M (WordPiece). GLiNER2 splits texts into words by itself first; that
part is not here. potion-base-2M has the same file as potion-base-8M, and potion-retrieval-32M as potion-base-32M.

**BPE**, added later: multilingual-reranker-small (vocabulary 256,000, 580,604 merges), x86_64, tokenizers 0.23.3: no difference in 859,244 texts of the sets above, here with
40,000 random and 10,000 damaged texts.

**tokenizers 1.0.1** (released 2026-12-24, a rewrite; four tokenizers tested): no difference on the public texts. The three
Unigram tokenizers also have none on code points and random texts. bert-base-uncased differs in 113 of 278,016 code point
texts and 380 of 50,000 random texts. Checked one character at a time, 142 differ: version 1.0 treats them as punctuation
(such as U+061D and U+166D), the older tables of 0.23.3 do not. If transformers moves to 1.0, generate the tables again.

**Speed**, one thread, Intel Core Ultra 7 165H (P-core), g++ 15.2 -O2, full-length texts. The package ran with
`encode_batch_fast` and one thread.

| Tokenizer | Texts | Texts/s | Tokens/s | Package, texts/s | Factor |
|---|---|---|---|---|---|
| paraphrase-multilingual-MiniLM | MASSIVE, about 47 bytes | 460,000 | 4.8 million | 58,000 | 8 |
| | Wikipedia, about 470 bytes | 66,000 | 5.1 million | 6,800 | 10 |
| bert-base-uncased | MASSIVE | 1,050,000 | 15.7 million | 67,000 | 16 |
| | Wikipedia | 144,000 | 17.1 million | 10,600 | 14 |
| potion-multilingual-128M | MASSIVE | 430,000 | 3.3 million | 45,000 | 10 |
| | Wikipedia | 58,000 | 4.3 million | 6,000 | 10 |

| Tokenizer | Compiled file | Load compiled | Package loads JSON |
|---|---|---|---|
| paraphrase-multilingual-MiniLM | 8.5 MB | 2.0 ms | 302 ms |
| bert-base-uncased | 0.5 MB | 0.4 ms | 157 ms |
| potion-multilingual-128M | 16.3 MB | 3.4 ms | 630 ms |

**One text of 32 MB** (Apple M5 Pro): at most 1.0 s and 1 GB of memory (the letter `a` repeated). Mixed Wikipedia text with
a limit of 128 tokens: 0.09 s and less than 100 MB.

**Compilers:** g++ 15.2 and g++ 8.5 on x86_64, clang on aarch64. g++ on aarch64 is not tested yet.

### Test data

Only downloaded for the test, not part of this repository.

| Data | Source | License |
|---|---|---|
| MASSIVE 1.1, 52 languages | https://github.com/alexa/massive | CC BY 4.0 |
| Wikipedia 2023-11-01, 52 languages | https://huggingface.co/datasets/wikimedia/wikipedia | CC BY-SA 3.0, GFDL |
| tweet_sentiment_multilingual, 8 languages | https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual | CC BY 3.0, Twitter terms |

The tables in `unicode_tables.inc` are derived from Unicode data (Unicode License v3).
