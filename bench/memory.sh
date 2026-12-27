#!/bin/bash
# Test A: memory per process, and how much N processes share. No speed numbers are taken from here.
# Usage: memory.sh MODELS_DIR VARIANTS_DIR TOK_DIR BUILD_DIR OUT_JSONL
M=paraphrase-multilingual-MiniLM-L12-v2
run() { # tag, model file, options
  t=$1 f=$2; shift 2
  for n in 1 4; do for r in 1 2; do
    "$BLD/ort_bench" --model "$f" --tokens "$TOK/$M.short.bin" --cpus 12-15 --pin --procs $n --secs 1 --warm 0.5 --tag "$t" "$@" >> "$OUT" || echo "FAILED $t"
  done; done
}
MOD=$1 VAR=$2 TOK=$3 BLD=$4 OUT=$5
# The caller holds the CPU lock (shared): about 5 minutes for all, or one form at a time with ONLY=fp32 / ONLY=int8.
for p in ${ONLY:-fp32 int8}; do
  if [ $p = fp32 ]; then f=$MOD/$M/onnx/model.onnx; else f=$VAR/$M.int8.onnx; fi
  run "$p one file" "$f"
  run "$p external data" "$VAR/$M.$p.ext/model.onnx"
  run "$p external data, no prepacking" "$VAR/$M.$p.ext/model.onnx" --no-prepack
  run "$p ORT format, mmap" "$VAR/$M.$p.ortdir/model.ort" --ort-mmap
  run "$p ORT format, mmap, no prepacking" "$VAR/$M.$p.ortdir/model.ort" --ort-mmap --no-prepack
done
echo DONE
