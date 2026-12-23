"""The characters kanaformer reads and writes, counted over its training targets.

Counts every character of the training targets (sentences with a sure reading, outside the
held-out sites) in the text and in the reading, and keeps the most frequent text characters
that together make up COVERAGE of all text characters. Stage 4 decides what a model does
with the rest (an unknown token, or leaving those sentences out); the share of sentences
written only with kept characters is reported to help decide.

Writes manifests/charset.json (sizes), manifests/text_chars.txt and
manifests/reading_chars.txt (the kept characters, most frequent first, one per line with
its count), and the full counts to <cache>/charset/.

Usage:
    python -m kanaformer.data.charset [--jobs 8]
"""

import argparse
import concurrent.futures
import json
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from kanaformer.paths import MANIFESTS, cache

COVERAGE = 0.9999
MAX_CODE = 0x110000
BATCH = 5000  # documents read at a time: a whole file at once took 2.9 GB in every worker


def _targets(name):
    """The training targets of one reading file, a batch at a time: (texts, readings)."""
    held = np.load(cache("split", "fineweb2") / f"{name}.heldout.npy")
    file = pq.ParquetFile(cache("readings", "fineweb2") / f"{name}.parquet")
    start = 0
    for t in file.iter_batches(batch_size=BATCH, columns=["sentences", "readings", "target"], use_threads=False):
        sents = t.column("sentences")
        batch_held = pa.array(held[start:start + t.num_rows])
        start += t.num_rows
        keep = pc.and_(pc.list_flatten(t.column("target")),
                       pc.invert(pc.take(batch_held, pc.list_parent_indices(sents))))
        yield (pc.filter(pc.list_flatten(sents), keep).to_pylist(),
               pc.filter(pc.list_flatten(t.column("readings")), keep).to_pylist())
    if start != len(held):
        raise ValueError(f"{name}: {start} documents read, {len(held)} in the held-out split")


def _codes(strings):
    return np.frombuffer("".join(strings).encode("utf-32-le"), dtype=np.uint32)


def _count(strings):
    return np.bincount(_codes(strings), minlength=MAX_CODE)


def count_file(name):
    text = np.zeros(MAX_CODE, dtype=np.int64)
    reading = np.zeros(MAX_CODE, dtype=np.int64)
    sentences = 0
    for texts, reads in _targets(name):
        text += _count(texts)
        reading += _count(reads)
        sentences += len(texts)
    return text, reading, sentences


def covered_file(args):
    name, kept = args
    allowed = np.zeros(MAX_CODE, dtype=bool)
    allowed[kept] = True
    covered = sentences = 0
    for texts, _ in _targets(name):
        covered += sum(bool(allowed[_codes([s])].all()) for s in texts)
        sentences += len(texts)
    return covered, sentences


def supervised():
    """Text and readings of the Tatoeba and Claude training sentences."""
    texts, reads = [], []
    for name in ("tatoeba_train", "claude_sentences"):
        t = pq.read_table(cache("readings") / f"{name}.parquet", columns=["sentence", "reading"])
        texts += t.column(0).to_pylist()
        reads += t.column(1).to_pylist()
    return texts, reads


def write_chars(path, counts, codes):
    path.write_text("".join(f"{chr(c)}\t{counts[c]}\n" for c in codes), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    names = sorted(p.stem for p in cache("readings", "fineweb2").glob("*.parquet"))
    text = np.zeros(MAX_CODE, dtype=np.int64)
    reading = np.zeros(MAX_CODE, dtype=np.int64)
    sentences = 0
    with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
        for t, r, n in pool.map(count_file, names):
            text += t
            reading += r
            sentences += n
    s_texts, s_reads = supervised()
    text += _count(s_texts)
    reading += _count(s_reads)

    order = np.argsort(-text, kind="stable")
    order = order[text[order] > 0]
    cumulative = np.cumsum(text[order]) / text.sum()
    kept = order[:int(np.searchsorted(cumulative, COVERAGE)) + 1]
    r_order = np.argsort(-reading, kind="stable")
    r_order = r_order[reading[r_order] > 0]

    with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
        covered = list(pool.map(covered_file, [(n, kept) for n in names]))
    allowed = np.zeros(MAX_CODE, dtype=bool)
    allowed[kept] = True
    s_covered = sum(bool(allowed[_codes([s])].all()) for s in s_texts)
    web_covered = sum(c for c, _ in covered)

    out = cache("charset")
    write_chars(out / "text_counts.tsv", text, order)
    write_chars(out / "reading_counts.tsv", reading, r_order)
    write_chars(MANIFESTS / "text_chars.txt", text, kept)
    write_chars(MANIFESTS / "reading_chars.txt", reading, r_order)
    summary = {"coverage": COVERAGE, "web_sentences": sentences, "supervised_sentences": len(s_texts),
               "text_characters": int(text.sum()), "distinct_text_characters": len(order),
               "kept_text_characters": len(kept), "rarest_kept_count": int(text[kept[-1]]),
               "web_sentences_fully_kept": round(web_covered / sentences, 5),
               "supervised_sentences_fully_kept": round(s_covered / len(s_texts), 5),
               "reading_characters": int(reading.sum()), "distinct_reading_characters": len(r_order)}
    (MANIFESTS / "charset.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
