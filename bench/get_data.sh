#!/bin/bash
# Public data for test A. Usage: get_data.sh DATA_DIR
set -e
mkdir -p "$1"; cd "$1"
H=https://huggingface.co/datasets
W=$H/mteb/WebFAQRetrieval/resolve/f64f483ad0f31d2e78209d524c14a4a867965959
get() { [ -s "$1" ] || { curl -sfL --retry 3 -o "$1.part" "$2"; mv "$1.part" "$1"; }; }
get heb-corpus.parquet   $W/heb-corpus/test-00000-of-00001.parquet
get heb-queries.parquet  $W/heb-queries/test-00000-of-00001.parquet
get heb-qrels.parquet    $W/heb-qrels/test-00000-of-00001.parquet
get eng-corpus-0.parquet $W/eng-corpus/test-00000-of-00004.parquet
get eng-queries.parquet  $W/eng-queries/test-00000-of-00001.parquet
B=$H/facebook/belebele/resolve/c8e56b6fb6e58e7000e648ffb8828375ac7c059b/data
get belebele_eng_Latn.jsonl $B/eng_Latn.jsonl
get belebele_heb_Hebr.jsonl $B/heb_Hebr.jsonl
get stsb-test.jsonl.gz $H/mteb/stsbenchmark-sts/resolve/96943a16ea6a35129e253c659081cb59daf81b30/test.jsonl.gz
ls -la; echo DONE
