# Vertica behaviour verified for this project

Every fact here comes from a test, named in the text. Check again on other versions.

**Test system:** Vertica 26.4.0-0, single node, Ubuntu 26.04 (glibc 2.43), x86_64, 22 hardware threads of three kinds (fast and
slow cores, AVX2 and AVX-VNNI, no AVX-512), 61 GB of memory. ONNX Runtime 1.32.0. Tests of 2026-12-27.
**Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, revision `e8f8c211`, Apache-2.0, files
`onnx/model.onnx` (fp32, 470 MB) and `onnx/model_qint8_avx512_vnni.onnx` (int8, 118 MB). 384 dimensions.
**Second system (marked "Eon"):** Vertica 26.3.0-2, Eon mode, 5 nodes (primary subcluster of 3, secondary of 2), RHEL 8.10 (glibc 2.28, g++ 8.5), x86_64 with AVX-512 and
VNNI, 2 cores and 15 GB per node. Function and correctness only, no speed numbers. Results in section 9.
**Code:** a test library, `results/udx/scripts/spike`. **Raw output:** `results/udx`. Section 10 has what the product added. All functions ran fenced; no unfenced function was made.

"Short texts" are 100,000 generated customer-support sentences in English, German, Hebrew and French, 15.3 tokens on
average, 32 at most. They are repetitive; real texts are longer, so do not use the speeds as a promise.

## 1. ONNX Runtime inside the UDx process

- **It works.** The library loads `libonnxruntime.so.1` with `dlopen` and uses its C API. The first call in Vertica gave the right
  result.
- **Correct:** 2,000 texts (Latin, Hebrew, Arabic, Thai, Japanese, emoji, cut at 128 tokens, up to 10,000 bytes), text in and
  embedding out with the C++ tokenizer, against tokenizers 0.23.3 and ONNX Runtime in Python. fp32: largest difference of
  one element 1.2e-7. int8 with one text per batch: the same. Scalar and transform function agree.
- **int8 depends on the batch.** With 32 texts per batch, 1,999 of 2,000 int8 embeddings differ from the one-text result (lowest cosine
  0.967). This model file uses dynamic quantization: the number range is taken from the whole batch. fp32 does not have this
  effect. An IMMUTABLE function must give one value per text, so **int8 needs one text per batch** (cost: next section).
- **A text constant has no type** for a function declared with `addAny`: `embtext('abc')` failed, `embtext('abc'::VARCHAR)` worked. Declare VARCHAR and LONG VARCHAR as two
  factories instead.
- **How it is delivered:** `CREATE LIBRARY ... DEPENDS 'libonnxruntime.so.1:model.onnx:...'`. Vertica copies the files next to the library,
  with their own names, and `ServerInterface::getDependencies()` returns a map from file name to full path. Links are followed.
- **No conflict seen.** The process has the system's `libstdc++`, and OpenSSL and Kerberos from Vertica
  (`pinfo(... note='libs')`). ONNX Runtime exports two functions and one version tag, has no OpenMP, and was loaded with `RTLD_LOCAL`.
  `RTLD_NODELETE` keeps it mapped, because a library with threads must not be unmapped.
- **Compiler ABI:** no question with the C API, no C++ types cross the border.
- **Static linking:** not tested. There is no static Linux build in the release; it would have to be built from source. DEPENDS works, so
  there was no reason to.

What the prebuilt release needs, read from the ELF files, against the Rocky Linux 8.10 and 9 packages:

| | needs (x86_64 and aarch64) | EL 8 has | EL 9 has |
|---|---|---|---|
| glibc | 2.28 | 2.28 | 2.34 (and one symbol set of 2.35) |
| libstdc++ | GLIBCXX_3.4.22, CXXABI_1.3.11 | 3.4.25, 1.3.11 | 3.4.29, 1.3.13 |

Every single symbol version is present on both, for both processors (`subset.py`). There is no room on EL 8: a later release that needs
glibc 2.29 will not run there. Pin the version and check each new one. It runs on RHEL 8.10 (Eon). **Not yet run** on EL 9 or on aarch64.

- Our library must be built on the oldest system: the Ubuntu build needs glibc 2.34. The g++ 8.5 build compiles without changes,
  needs glibc 2.14 and GLIBCXX_3.4.21, and passed the 2,000-text test in Vertica.

## 2. Life of the fenced process

- **One process per session and node** (seen on 5 nodes, Eon). All functions of the library and all their instances run as threads of that process
  (same pid, different thread ids). Two sessions have two processes. Two C++ libraries in one session share one process (section 12).
- It starts at the first UDx call of the session and ends with the session (`udx_fenced_processes`: DOWN, process gone).
- **The model stays loaded between statements** when it is held in a static variable.
- An error reported with `vt_report_error` does not end the process. **A cancelled statement does**, and so does a timeout: the next call gets a new
  process and loads the model again.
- So a connection pool keeps the models warm. A client that opens a session per query pays the first call each time.

First and later calls, one short text as a constant, new vsql session each time, exclusive use of the machine, three runs, milliseconds at the client:

| Model file | first `embed` of a session | later calls |
|---|---|---|
| fp32, one file | 574 to 633 | 17 to 23 |
| int8, one file | 200 to 235 | 11 to 15 |
| int8, weights in a second file | 106 to 128 | 8 to 16 |

Starting the process (first call of any fenced function) takes 13 to 20 ms of its own, `SELECT 1` 2 to 3 ms. The files were in the page cache.

- **60-second limit:** a `processBlock` call of a scalar function that takes longer ends with "ERROR 8092: ... timed out in receiving a UDx
  message" (tested with a sleep of 70 s; parameter `UDxFencedBlockTimeout`). A `processPartition` call of 70 s was not stopped.

## 3. Memory

One process, one thread, after 1,000 texts, from `/proc/self/smaps_rollup` in MB:

| Model file | Private | Mapped from the file, can be shared | Highest total |
|---|---|---|---|
| fp32, one file | 570 | - | 856 |
| fp32, weights in a second file | 243 | 119 | 405 |
| int8, one file | 193 | - | 255 |
| int8, weights in a second file | 76 | 101 | 221 |

- **Processes can share the weights.** ONNX Runtime maps weights that are stored as "external data". With three sessions at once, each had 76
  to 81 MB of its own (int8) and the 101 MB of mapped weights were common (counted as shared). With one file, each had about 197 MB of its own.
  Most of the shared part is the word table, 96 MB (int8) or 384 MB (fp32).
- The two-file form is made with the `onnx` Python package (`ext.py`). The computed values are the same.
- **Share one session between all threads.** 16 instances with one session: at most 0.9 GB (int8) and 1.2 GB (fp32). With a session
  for each instance: 3.3 GB and 8.9 GB, and slower.
- The memory pool ("arena") of ONNX Runtime keeps the peak: 604 MB private after 16 threads with int8 and 32 texts per batch, 299 MB with one
  text per batch.
- **Resource pools count only what the factory declares** in `getPerInstanceResources` (`scratchMemory`). The method can read the function's parameters. A call that
  declared 60 GB was refused ("ERROR 3587: Insufficient resources"); declaring 64 or 1,000 MB reserved 92 or 1,028 MB. The real use is not
  checked. The default in the 26.4 header is 10 MB.
- `FencedUDxMemoryLimitMB` was not changed here. In the sister project it limits the address space, mapped files included. Our processes had
  up to 2.4 GB of address space, so a low limit would break them.

## 4. Threads

How many instances run at once on one node (100,000 rows; functions `probe` and `probet`):

| Call | Instances |
|---|---|
| Scalar function in SELECT, WHERE, INSERT ... SELECT, GROUP BY or a join, on a table scan | **1**, also with 10 storage containers or 1 million rows |
| Scalar function above `ROW_NUMBER() OVER(PARTITION BY ...)` | 14 |
| `OVER(PARTITION BEST)` | 9 to 16, once only 2 |
| `OVER(PARTITION NODES)`, `OVER(PARTITION ROW)`, `OVER()` | 1 |
| `OVER(PARTITION BY MOD(id, 22))` | 4 |

- IMMUTABLE or VOLATILE makes no difference for the scalar function.
- **The declared memory decides the number for PARTITION BEST:** 1 MB gave 16 instances, 64 MB 14, 512 MB 3, 2,000 MB 1. That fits the query budget
  of the pool (2,251 MB here) divided by the declared memory. So the way to respect a pool is to declare honest memory and add no threads of our own.
- The other steps of the query count too. The same function gave 14 or 9 instances under different aggregates, and once 2. We think they share the budget, but did not
  prove it. **Do not count on a fixed number.**
- Three sessions at once got 14 instances each: Vertica does not lower the number when other queries run.
- `EXECUTIONPARALLELISM` limits the threads of a query by the documentation. Not tested: it needs a change of a resource pool.
- The documentation says that `PARTITION ROW` calls the function once per row. For our function it was one call with all 100,000 rows.

## 5. Scalar or transform function

100,000 short texts, exclusive use of the machine, token ids as input, model loading included, one run each:

| Call | int8 texts/s | fp32 texts/s |
|---|---|---|
| Scalar function (1 thread) | 388 | 154 (5,000 texts) |
| Scalar function, 8 threads inside ONNX Runtime | 1,074 | - |
| Scalar function, 16 threads inside ONNX Runtime | 975 | - |
| Transform function, PARTITION BEST (16 instances, one shared session) | **2,155** | **897** |
| The same, one text per batch | 1,877 | - |
| The same, a session per instance | 1,972 | 664 (20,000 texts) |
| Outside Vertica, same code, 14 threads | 2,404 | 906 (50,000 texts) |
| Outside Vertica, 16 threads | 2,470 | - |

- Vertica costs about 1% to 13% against the same code outside.
- One text per batch costs 13% (int8, PARTITION BEST) and makes the result independent of its neighbours.
- 16 instances are only 5.6 times faster than one: memory speed and the slow cores limit it. More threads did not help (22 threads outside: 2,370).
- **Block size of a scalar function:** at most 512 rows. It shrinks with the *declared* width of the argument: 32 rows for VARCHAR(65000), 2 rows for LONG
  VARCHAR(1000000), whatever the values hold.
- With 512 rows per block and the 60-second limit, one block of long texts can fail: 512 texts at 8 texts per second need 64 s.
- **Text in, vectors into a table** (the real load): 20,000 short texts, `INSERT ... SELECT embtextt(id, body) OVER(PARTITION BEST)`, int8, weights in a second file, model loading
  and tokenizer included, one run: 9.4 s, **2,127 texts per second** with 32 texts per batch; 12.8 s, **1,568 per second** with one text per batch and without the
  arena (0.48 GB at most, 0.11 GB private afterwards).

**Cancel** (fp32, statement interrupted after 6 s, time until the client had the error):

| Function | Time |
|---|---|
| Transform, batch 1,024, `cancel()` stops the running ONNX call | 0.01 to 0.06 s |
| Transform, batch 1,024, no `cancel()` | 1.5 s |
| Scalar, any variant | 1.1 to 2.0 s |

Vertica does **not** call `cancel()` of a fenced scalar function (its log line never appeared); it ends the process after about 2 s
(`UDxFencedCancelTimeout`). For a transform function it does call it, and `RunOptionsSetTerminate` then stops ONNX Runtime at once.

**In queries:**

- A call with constant arguments is computed once: `COSINE_SIMILARITY(v, emb(<constant>))` over 2,000 rows embedded 2 rows, not 2,000.
- Cheap conditions run first: `WHERE probei(ids) IS NOT NULL AND id < 500` on 100,000 rows sent 2,036 rows to the function; with `MOD(id, 100) = 1` 2,521.
- **New rows can embed themselves:** a column `v ARRAY[FLOAT, 384] DEFAULT vai_spike.emb(ids ...)` was filled by INSERT and by COPY, on one thread. An UPDATE of the source column does not change it.

## 6. Model files on every node

| Way | Tested | Result |
|---|---|---|
| DEPENDS of CREATE LIBRARY | yes, one node, 162 MB in 4 files besides the library | Works, 1.0 s. Each node holds it twice (the files and a tar), here about 325 MB |
| Path on every node, as a parameter | yes, one node | Works. The administrator must copy the files, also to new nodes |
| LONG VARBINARY chunks in a table, written to a local cache | not here | The sister project vvector does it. Needs a load step per node and subcluster |
| Vertica's internal file system (`VerticaDFS.h`) | no | Marked internal in the header, not in the documentation |

On Eon all 5 nodes had the files right after CREATE LIBRARY, those of the other subcluster too (section 9). The documentation warns that CREATE LIBRARY gets slower
on Eon with many dependencies.

## 7. Learned rules

- **`LOGISTIC_REG` does not take an array column:** "ERROR 11650: ... Unsupported column type [Array[Float, 384]]". With a view of 384 single columns it works (2,000
  rows: 2.0 s with Newton, 30 s with BFGS without converging) but refuses 200 rows: "Not enough number of appropriate samples". So it
  cannot be used for a few examples, and `learn` needs its own code.
- A transform function `learn(vec, label) OVER()` trained on 200 examples in 77 ms and on 2,000 in 612 ms (whole statement, one run, machine not reserved).
- The rule as text is 4.9 KB for 384 dimensions. It fits into a VARCHAR column of a customer table.
- **A rule from a table works in WHERE:** `WHERE score(v, (SELECT rule FROM rules WHERE name = 'x')) > 0.5`. Also in a view. A parameter
  (`USING PARAMETERS`) accepts only constants, no subquery.
- An SQL function (macro) cannot take an ARRAY argument: syntax error.
- The score equals `1 / (1 + EXP(-(DOT_PRODUCT(v, weights) + bias)))` with the built-in function, largest difference 2.7e-15.
- Speed on 100,000 vectors of 384 elements, one thread, exclusive use, second of two runs in one session: `score` with the rule from a subquery 419 ms, the built-in
  formula with `DOT_PRODUCT` and subqueries 840 ms, a plain scan of the vectors 36 ms. The fenced function is fast enough.

## 8. Array limits

- A function result of ARRAY[FLOAT] worked with 384, 1,024, 8,126, 20,000 and 100,000 elements. The bound is set in `getReturnType` and may depend on a parameter.
  Writing more elements than the bound is an error, no silent cut.
- As a column: `ARRAY[FLOAT, 384]` is 3,072 bytes, `ARRAY[FLOAT, 1024]` 8,192. Vertica has no 4-byte float.
- As an argument: 384 and 1,024 elements worked, elements are contiguous (`getFloatPtr(0)`).

## 9. Eon cluster, RHEL 8.10 (Vertica 26.3.0-2)

- **The library builds with the system's g++ 8.5 and runs**, with the same prebuilt ONNX Runtime 1.32.0 and all four files in DEPENDS.
- **All 5 nodes run it.** From a session on the primary subcluster its 3 nodes work, from a session on the secondary its 2 nodes. The secondary needed no extra
  step. 5,000 texts embedded on the primary and again on the secondary gave the same bits for every vector.
- **CREATE LIBRARY took 6.2 s**, all 5 nodes together, one run. The library folder on node 1 held 310 MB: 162 MB of files and a tar
  with the same content. On the other four nodes we saw only that the free space fell by about 300 to 350 MB.
- **Instances with PARTITION BEST:** with 64 MB declared 1 per node for 5,000 rows and 2 per node for 100,000 rows. With 1,400 MB declared 1 per node for
  100,000 rows (query budget about 2.8 GB).
- **Memory** of the process after its share of 5,000 texts, int8, one text per batch: 42 to 46 MB private, 46 to 50 MB mapped from files,
  peak 142 MB (peak read on the 2 secondary nodes). Available memory was 14.4 GB or more each time we looked; it was not sampled continuously.
- **DEFAULT works:** INSERT ... SELECT, INSERT ... VALUES and COPY filled the vector, from both subclusters, with the same bits as the bulk function.

**Another processor gives other int8 vectors.** The 2,000 texts of section 1, one text per batch, same files, this processor (AVX-512 with VNNI) against the first one (AVX2 with
AVX-VNNI):

| | int8 | fp32 |
|---|---|---|
| Largest difference of one element | 0.077 | 3.9e-7 |
| Texts with a difference above 0.00001 | 95 of 2,000 | 0 |
| Texts with a difference above 0.001 | 75 of 2,000 | 0 |
| Lowest cosine between the two vectors of a text | 0.9946 | 1.0000 |
| Largest change of a cosine with another text | 0.034 | 5.8e-7 |
| Same best hit in a search (1,712 different texts) | 100% | 100% |
| Common hits in the best 10 | 99.92% | 100% |

- fp32 is not bit-identical either, only equal to about 6 digits.
- For comparison: int8 against fp32 on one machine has a lowest cosine of 0.929 and a median of 0.995. The change by the processor is much smaller than the change by int8 itself.
- We did not study the cause. The effect on learned rules near their threshold was not measured. The texts are mostly short and generated.

## 10. Found while building `vai.embed`

- **DROP LIBRARY ... CASCADE drops tables.** A table with a column `DEFAULT vai.embed(body)` depends on the function. CASCADE removed the whole table with
  its rows, without a message (26.4). The documentation speaks only of functions. Without CASCADE, `DROP FUNCTION` stops and names the table. So
  `sql/uninstall.sql` never uses CASCADE. After `ALTER TABLE ... ALTER COLUMN ... DROP DEFAULT` the vectors stay and the uninstall works.
- `CREATE OR REPLACE LIBRARY` and `CREATE OR REPLACE FUNCTION` are safe: the table with the DEFAULT stayed and kept working, also with another set of models.
- **`getDependencies()` works at plan time**, in `getReturnType` and `getPerInstanceResources`. So the size of the result can come from a file of the library.
- **A key of any type:** `addAny()` for the arguments, then copy the bytes of the column for types of fixed size (the SDK does the same), and the text for
  the others. Tested with INT, VARCHAR, UUID, NUMERIC, FLOAT, DATE, TIMESTAMPTZ, BOOLEAN, CHAR and VARBINARY.
- **Two functions with one name**, `embed(VARCHAR)` and `embed(LONG VARCHAR)`, accept a text constant without a cast.
- **ONNX Runtime refuses weights behind a symbolic link** that leaves the folder of the model. Hard links work.
- **ONNX Runtime can write the weights to a second file itself** (session setting `session.optimized_model_external_initializers_file_name`, no optimization). Python is
  not needed to install.
- The time limit per block showed only on real tables: rows from system tables came in small blocks.
- **More int8 vectors change with the processor than section 9 says:** 27 of 200 (13.5%) for the test texts of the product, which are longer and in 14 languages. Largest
  difference 0.057, lowest cosine 0.9951. The same program file gave 200 of 200 on the first processor, so it is the processor and not the build.

## 11. Found while building `vai.learn`

- **RETURN_NULL_ON_NULL_INPUT made a function in WHERE 7 times slower:** 2.6 s instead of 0.35 s for 100,000 rows, with the rule from a subquery. In a SELECT list the difference was
  small. So our functions check for NULL themselves.
- **`DROP FUNCTION` with an array argument:** `ARRAY[FLOAT]` is a syntax error, but `FLOAT[]` works: `DROP FUNCTION vai.predict(FLOAT[], VARCHAR)`. `vai.name()` is only for functions with
  arguments of any type. This also makes an uninstall without CASCADE possible.
- `GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA vai` covers the transform functions too.
- A subquery as an argument inside an aggregate is refused: "ERROR 2133: Aggregate function calls cannot contain subqueries".
- A vector with two elements and NULL inside arrives as a number that is not finite (`vfloat_null` is a NaN).
- vsql with several `-c` runs only the last one.
- **Two forms of a transform function** (`learn` with a BOOLEAN or a VARCHAR label) work under one name, also with different names of the result columns. A string literal as label takes the
  VARCHAR form, an INT the BOOLEAN form ("ERROR 2829: Could not convert integer 2 ... to a boolean").
- A scalar function that returns VARCHAR needs its own `getReturnType` with the length.
- int8 and rules on two processors: 0 of 2,000 texts changed sides, see `results/udx/learn.txt`.

## 12. Found while building `vai.classify`

- **PARTITION BEST looks at the number of rows, not at the cost of the function.** One node, 22 threads, function that needs 60 ms and more per row, busy threads counted: 1 for 200 rows,
  4 for 2,000, 16 for 20,000, with 43 MB declared. With 222 MB declared 9 for 20,000. `PARTITION BY MOD(id, 16)` used 6 threads for 200 rows; `PARTITION BY id` only 1.
- **Two libraries in one session share one process** when both are fenced C++: `embed` and `classify`, each with its own copy of ONNX Runtime, worked in one query.
- A parameter that is declared as "not NULL" gives Vertica's own error: "ERROR 7108: Parameter 'categories' cannot be NULL".
- `FILLER` columns with their types belong into the column list of COPY.
- **Freed memory stays in the process:** without the memory pool of ONNX Runtime, the C library still kept about 500 of 550 MB after 8 threads. `malloc_trim(0)` gave 260 of 470 MB back.
- CREATE LIBRARY with 1.1 GB in DEPENDS took less than 7 s together with a first call, one node. Vertica prints "WARNING 8818: Library and dependencies have a combined size of 1.09 GB"
  and goes on. It works on the 5-node Eon cluster too.

## 13. Found while building `vai.rerank`

- **A few rows need an OVER clause that spreads them:** 20 rows with 22 threads: `PARTITION BEST` 2.2 s (one instance), `PARTITION BY MOD(HASH(id), n)` 0.5 to 0.6 s for n = 8, 16, 32 and
  64, `PARTITION BY id` 0.6 s, `PARTITION BY` a row number 0.4 to 0.5 s.
- **`ORDER BY` a FLOAT with DESC puts NULL first.** A function that can return NULL as score needs `WHERE score IS NOT NULL` around it.
- `COSINE_SIMILARITY` is in the schema `public`. After `SET SEARCH_PATH TO x` without `public`: "ERROR 3457: Function COSINE_SIMILARITY(array[float], array[float]) does not exist".
- The first call of a session costs 0.2 to 0.3 s more: start of the process and load of 268 MB of int8 weights, which were in the file cache.
- More threads help less than expected: ONNX Runtime with one thread per call did 7.5 pairs per second with 1 thread and 45 with 9 (fast and slow cores, common power limit). Python was not
  faster.

## Still open

1. A node added later: does it get the library files by itself. Backup, restore and upgrade.
2. aarch64, EL 9, x86_64 without VNNI (int8 may differ more there), and mixed processors inside one cluster.
