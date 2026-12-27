#!/usr/bin/env python3
"""Download public texts for the exactness test. Writes one JSON string per line.

Nothing of this is stored in the repository. Sources and licenses are in docs/tokenizer.md.
Needs: pip install pyarrow huggingface_hub.  Run: make_corpus.py OUT_DIR
"""
import io
import json
import os
import sys
import tarfile
import urllib.request

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

MASSIVE = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
WIKI = "datasets/wikimedia/wikipedia/20231101."
WIKI_LANGUAGES = ("en he ar fa ur zh ja ko th hi bn ta te ml mr ne si my km lo ka hy am el ru uk bg de fr es "
                  "it pt pl cs hu fi tr vi id sw yi ckb dv bo ug kn gu pa or as sa zh-classical").split()
TWEETS = "datasets/cardiffnlp/tweet_sentiment_multilingual"


def write(path, texts):
    n = 0
    with open(path, "w") as f:
        for t in texts:
            if t:
                f.write(json.dumps(t) + "\n")
                n += 1
    print(os.path.basename(path), n, flush=True)


def massive(per_language=1500):
    with urllib.request.urlopen(MASSIVE) as r, tarfile.open(fileobj=io.BytesIO(r.read())) as tar:
        for member in tar:
            if member.name.endswith(".jsonl") and "/._" not in member.name:
                for i, line in enumerate(tar.extractfile(member)):
                    if i >= per_language:
                        break
                    yield json.loads(line)["utt"]


def wikipedia(fs, language, articles=150):
    """Paragraphs of the first articles, and every tenth article as one long text."""
    files = sorted(fs.glob(f"{WIKI}{language}/*.parquet"))
    with fs.open(files[0], block_size=1 << 20) as f:
        batch = next(pq.ParquetFile(f).iter_batches(batch_size=articles, columns=["text"]))
    for i, text in enumerate(batch.column(0).to_pylist()):
        if i % 10 == 0:
            yield text
        else:
            yield from text.split("\n")[:25]


def tweets(fs):
    for path in fs.find(TWEETS):
        if path.endswith((".jsonl", ".txt", ".csv")) and "README" not in path:
            with fs.open(path) as f:
                for line in f.read().decode("utf-8", "replace").splitlines():
                    try:
                        yield json.loads(line)["text"]
                    except (ValueError, KeyError, TypeError):
                        yield line


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    fs = HfFileSystem()
    write(f"{out}/massive.jsonl", massive())
    write(f"{out}/tweets.jsonl", tweets(fs))
    for language in WIKI_LANGUAGES:
        try:
            write(f"{out}/wiki_{language}.jsonl", wikipedia(fs, language))
        except (IndexError, OSError) as e:
            print("skipped", language, repr(e), flush=True)


if __name__ == "__main__":
    main()
