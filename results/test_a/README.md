# Test A: speed and memory of small text models on CPU

Measured on 2026-12-27, outside Vertica. Question: are the models fast enough to run inside a C++ UDx?

| Limit (one node) | Result | |
|---|---|---|
| Transformer model: 500 short texts/s | int8 1,724/s, fp32 613/s, both over 65 s | pass |
| Static model: 10,000 texts/s | 35,000/s on one thread, 361,000/s on all threads, tokenizing included | pass |

Short means 16-32 tokens. Tokenizing is **not** included in any transformer or reranker number.

## Conditions

- Workstation, Intel Core Ultra 7 165H: 6 P-cores, 8 E-cores, 2 low-power cores, 22 hardware threads. AVX2 and AVX-VNNI, no AVX-512.
  61 GB RAM. Ubuntu 26.04. A mobile processor: it reached 100-103 C in every C++ transformer run, so all numbers are thermally limited.
- ONNX Runtime 1.32.0 (prebuilt CPU release), called from C++ (`bench/ort_bench.cpp`, g++ 15.2). Python packages: `python_packages.txt`.
- Texts: public FAQ questions and answers (WebFAQ), half English, half Hebrew, 2,048 per length class. The classes are cut by the
  MiniLM tokenizer: short 16-32 tokens (mean 24), medium 96-160 (mean 121), long 256-512 (mean 335). Token counts for each model:
  `token_info.json`. Before this selection the median text had 48 (English) and 56 (Hebrew) tokens, so a typical FAQ text is longer than "short".
- Input is token ids made beforehand with the Hugging Face tokenizer. Batches are made from texts sorted by length.
- "22 processes": one single-threaded process per hardware thread, each with its own session, as many Vertica sessions would run it.
- Every run in `speed_final`, `static_tok`, `gli` and `speed_batch` held an exclusive CPU lock. The load of other processes was
  measured during each run; a run with more than 0.6 cores of other load was thrown away and repeated. An idle Vertica server
  (about 0.1 core) and an idle LLM server (about 20-29 GB of memory) were present. In the 65 s runs the other load was 0.04-0.27 cores.
- Quality and memory checks ran with a shared lock, next to other jobs. That does not change their results. Take no speed from them.

## Transformer embedding model, whole machine

Model: `paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensions. Median of the repeats.

| Run | Texts/s | Tokens/s | Repeats |
|---|---|---|---|
| int8, short, 22 processes, batch 16, **65 s** | **1,724** | 41,000 | 2 (1,707 / 1,741) |
| fp32, short, 22 processes, batch 16, **65 s** | **613** | 14,500 | 2 (611 / 616) |
| int8, short, 22 processes, batch 1, 8 s | 1,653 | 39,000 | 3 (1,607-1,692) |
| int8, short, 14 processes (P and E cores), batch 16, 8 s | 1,716 | 41,000 | 2 |
| int8, short, **one session with 22 threads**, batch 16, 8 s | **443** | 10,600 | 2 |
| int8, medium, 22 processes, batch 8, 8 s | 261 | 31,500 | 2 |
| int8, long, 22 processes, batch 1, 8 s | 72 | 24,200 | 2 |

- int8, sustained: 1,876/s in the first 10 s, 1,682/s in the last 30 s (-10%). Frequency 2.9 GHz at the start, 2.6 GHz at the end.
- Many single-thread sessions are 3.9 times faster than one session with many threads.
- 14 processes are as fast as 22.
- The model is shipped with a limit of 128 tokens. The long runs went past it (up to 512). With the limit, a long text costs about as much as a medium one.
- At these rates (arithmetic, not a measurement) 1 million texts take about 10 minutes (short), 64 minutes (medium), 3.9 hours (long).
- One P-core thread, best batch, one repeat of 3 s: int8 281 / 54 / 14 texts/s (short / medium / long), fp32 124 / 23 / 6.7.
  Best batch: 8-16 for short, 4-8 for medium, 1 for long. Larger batches are slower for medium and long texts.

## Second embedding model

`granite-embedding-97m-multilingual-r2`, 384 dimensions, short texts, 22 processes, batch 16, 8 s, 2 repeats: int8 1,163/s, fp32 465/s
(fp32 just misses the limit). `multilingual-e5-small` has the same network size as MiniLM, so the same speed is expected; it was not measured.

## Quality

| Model | Precision | STS Benchmark, English (Spearman) | Belebele, Hebrew question to Hebrew passage (nDCG@10) |
|---|---|---|---|
| MiniLM | fp32 | 0.844 | 0.680 |
| MiniLM | int8 | 0.842 | 0.668 |
| MiniLM | int8, batch 1 | 0.842 | 0.667 |
| Granite 97M | fp32 | 0.779 | 0.744 |
| Granite 97M | int8 | 0.772 | 0.612 |
| Granite 97M | int8, the best on Belebele of 3 other settings | 0.770 | 0.650 |
| Static, potion-multilingual-128M | fp32 | 0.718 | 0.590 |

1,379 sentence pairs; 900 questions over 488 passages. Small tests: small differences may be chance.

- C++ matches the original Python model: cosine 1.000000 for MiniLM, Granite (128 texts per length class) and the static model (all texts).
- int8 against fp32, MiniLM, cosine mean / worst of 2,048: short 0.987 / 0.930, medium 0.983 / 0.939, long 0.967 / 0.904. Granite, short: 0.953 / 0.904.
- **With int8 the vector of a text depends on the other texts in its batch.** The same short text alone and in a batch of 32: cosine mean 0.993,
  worst 0.934 (fp32: 1.000000). Dynamic int8 takes its scale from the whole batch. With batch 1 the vector depends only on its own text, and on
  the whole machine batch 1 was only 4% slower.
- int8 = `quantize_dynamic` of ONNX Runtime, QInt8, per tensor, on MatMul, Gemm and Gather (`bench/variants.py`).
- Not tested: whether int8 gives the same vectors on a CPU without VNNI or on aarch64.

## Static model

`potion-multilingual-128M`, 256 dimensions, short texts, 2 repeats within 2%.

| | 1 thread | 22 threads |
|---|---|---|
| Python package, end to end, tokenizing included | 35,000/s | 361,000/s |
| C++ lookup and mean, on token ids | 1.16 million/s | 7.9 million/s |

Tokenizing takes nearly all of the time, so the C++ tokenizer sets the real speed. For comparison, the Hugging Face tokenizer
alone, called from Python, made 30,000 short texts/s on one thread.

## Memory

MiniLM, short texts, batch 32, 2 repeats. MB. "Together" is the real total (PSS) of 4 processes.

| Model file | Private, each of 4 | Together, 4 processes |
|---|---|---|
| fp32, one file | 532 | 2,146 |
| fp32, external data file | 145 | 677 |
| fp32, external data, no prepacking | 63 | 433 |
| int8, one file | 175 | 721 |
| int8, external data file | 70 | 360 |
| int8, external data, no prepacking | 50 | 295 |
| int8, ORT format from a shared mapping | 68 | 367 |

- Yes, processes can share the weights: store them as ONNX external data. ONNX Runtime maps that file by itself. The ORT format gives about the same.
- The word table (most of the file) is shared. The matrix weights are copied by each process, unless prepacking is off. The speed without
  prepacking was not measured.
- Longer texts and larger batches need more private memory. Not measured.

## Reranker, classification, extraction (no limit set)

| Model | Task | Conditions | Result |
|---|---|---|---|
| multilingual-reranker-small | question + medium passage (mean 147 tokens) | C++, 22 processes, batch 8, 8 s, 2 repeats | int8 94 pairs/s, fp32 49 pairs/s |
| gliner2-multi-v1 | 5 labels | Python, PyTorch, 14 threads, batch 8, 4 x 200 short texts | 25 texts/s (24-27) |
| gliner2-multi-v1 | 5 entity types | same | 24 texts/s (23-27) |
| gliclass-x-base | 5 labels | same | 26 texts/s (23-27) |

- One P-core thread: GLiNER2 8.3 (labels) and 8.1 (entities) texts/s, GLiClass 9.7. So one process with many threads scales badly here too. Several processes
  should do better; that was not measured. Peak memory: GLiNER2 3.0 GB, GLiClass 1.3 GB per process. These times include tokenizing.
- Reranker: C++ fp32 matches PyTorch (largest logit difference 0.00001, 64 pairs). int8 against fp32: correlation 0.967 (256 pairs). The effect on ranking quality was not measured.
- ONNX for GLiClass: `gliclass-small-v1.0` ships two files. The fp32 file matches PyTorch. **The int8 file does not**: the same best label
  for only 12 of 24 texts (`gliclass_onnx.txt`). `gliclass-x-base` ships none.
- ONNX for GLiNER2: the official models and package have none. Community exports exist on Hugging Face (for example `lmo3/gliner2-multi-v1-onnx`, called
  experimental by its author). They were not tested.

## Not done

Thread and batch sweeps with 3 repeats, multilingual-e5-small, the English static model, a second reranker, int8 effect on reranking quality, other CPUs.

## Models and data

| Name | Revision | License (model or data card) |
|---|---|---|
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | e8f8c211 | Apache-2.0 |
| ibm-granite/granite-embedding-97m-multilingual-r2 | d0638e6c | Apache-2.0 |
| minishlab/potion-multilingual-128M | 73908c34 | MIT |
| Horizon-Labs/multilingual-reranker-small | 71cee4be | Apache-2.0 |
| fastino/gliner2-multi-v1 | ce747d79 | Apache-2.0 |
| knowledgator/gliclass-x-base | 4599a431 | Apache-2.0 |
| knowledgator/gliclass-small-v1.0 | 21edefaf | Apache-2.0 |
| ONNX Runtime 1.32.0 | release v1.32.0 | MIT |
| data: mteb/WebFAQRetrieval | f64f483a | CC-BY-4.0 |
| data: facebook/belebele | c8e56b6f | CC-BY-SA-4.0 |
| data: mteb/stsbenchmark-sts | 96943a16 | "unknown" on the card; used for scoring only, not copied here |

All are on huggingface.co under these names, except ONNX Runtime (github.com/microsoft/onnxruntime).

## Files

`speed_final.jsonl` final runs, `speed_batch.jsonl` batch sizes (one repeat), `static_tok.jsonl`, `gli.jsonl`, `memory.jsonl`, `quality.json`,
`quality_batch1.json`, `quality_granite_int8.json`, `gliclass_onnx.txt`, `tables.md` (made by `bench/summarize.py`).
To repeat: `bench/get_data.sh`, `prep.py`, `variants.py`, `build.sh`, `run_final.sh`, `quality.py`, `memory.sh`; usage is at the top of each file.
