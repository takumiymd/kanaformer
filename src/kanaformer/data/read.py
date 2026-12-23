"""Stage 3: readings for every training sentence, with word boundaries.

Readings come from readings.Reader: MeCab with UniDic cwj 2023.02, the corrections written
by hand in readings.py, and the ones reading_rules.py learned from Tatoeba's checked furigana.

For each cleaned FineWeb-2 file this writes <cache>/readings/fineweb2/<file>.parquet, one
row per document, in the same order as the cleaned file:

    id          the FineWeb-2 document id
    sentences   the document's sentences in order; null where one was dropped, and now
                also where one was taken from an exam (gone for good, not even context)
    readings    the reading of each sentence that is a training target, else null
    target      true where the sentence is a training target: the first copy of its text,
                with a sure reading
    wt, wr      for targets, each word's length in the text and in the reading, so a
                piece can be cut out of the middle with its reading (駅まで | にいく)
    wp          for targets, one letter per word for its part of speech (readings.POS_CLASS)

A sentence that is not a target (a repeat, or one with no sure reading) stays as text, so
it can still be the text before the cursor for the sentence after it.

The Tatoeba training sentences and Claude's sentences are read the same way, into
<cache>/readings/tatoeba_train.parquet and claude_sentences.parquet (columns sentence,
reading, wt, wr, wp; sentences without a sure reading are dropped).

Usage:
    python -m kanaformer.data.read [--jobs 8]
"""

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from kanaformer.data import reading_rules
from kanaformer.data.readings import POS_CLASS, Reader
from kanaformer.paths import MANIFESTS, cache

DICTIONARY = "unidic-cwj-202302"  # chosen in manifests/reading_check.json
LIST_U8 = pa.list_(pa.uint8())
DOC_SCHEMA = pa.schema([("id", pa.string()), ("sentences", pa.list_(pa.string())),
                        ("readings", pa.list_(pa.string())), ("target", pa.list_(pa.bool_())),
                        ("wt", pa.list_(LIST_U8)), ("wr", pa.list_(LIST_U8)), ("wp", pa.list_(pa.string()))])
SENTENCE_SCHEMA = pa.schema([("sentence", pa.string()), ("reading", pa.string()), ("wt", LIST_U8),
                             ("wr", LIST_U8), ("wp", pa.string())])

_reader = None


def _init_worker():
    global _reader
    _reader = Reader(str(cache("tools", DICTIONARY)), reading_rules.load())


def analyse(sentence):
    """(reading, word text lengths, word reading lengths, part-of-speech letters), or None."""
    words = _reader.words(sentence)
    if words is None or any(len(s) > 255 or len(r) > 255 for s, r, _ in words):
        return None
    return ("".join(r for _, r, _ in words), [len(s) for s, _, _ in words],
            [len(r) for _, r, _ in words], "".join(POS_CLASS.get(p, "U") for _, _, p in words))


def read_file(args):
    src_dir, dst_dir, name = args
    dst = dst_dir / f"{name}.parquet"
    stats_path = dst_dir / f"{name}.stats.json"
    if dst.exists() and stats_path.exists():
        return name, json.loads(stats_path.read_text())
    first = np.load(src_dir / f"{name}.first.npy")
    copy = np.load(src_dir / f"{name}.examcopy.npy")
    stats = dict(sentences=0, exam_copies=0, repeats=0, targets=0, no_reading=0, chars=0, reading_chars=0)
    tmp = dst.with_suffix(".parquet.part")
    writer = pq.ParquetWriter(tmp, DOC_SCHEMA, compression="zstd")
    k = 0
    for batch in pq.ParquetFile(src_dir / f"{name}.parquet").iter_batches(batch_size=2000,
                                                                         columns=["id", "sentences"]):
        cols = {c: [] for c in DOC_SCHEMA.names}
        for doc_id, doc in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
            sents, reads, target, wt, wr, wp = [], [], [], [], [], []
            for s in doc:
                row = (None, None, False, None, None, None)
                if s is not None:
                    stats["sentences"] += 1
                    if copy[k]:
                        stats["exam_copies"] += 1
                    elif not first[k]:
                        stats["repeats"] += 1
                        row = (s, None, False, None, None, None)
                    else:
                        a = analyse(s)
                        if a is None:
                            stats["no_reading"] += 1
                            row = (s, None, False, None, None, None)
                        else:
                            stats["targets"] += 1
                            stats["chars"] += len(s)
                            stats["reading_chars"] += len(a[0])
                            row = (s, a[0], True, a[1], a[2], a[3])
                    k += 1
                for col, v in zip((sents, reads, target, wt, wr, wp), row):
                    col.append(v)
            for c, v in zip(DOC_SCHEMA.names, (doc_id, sents, reads, target, wt, wr, wp)):
                cols[c].append(v)
        writer.write_table(pa.table(cols, schema=DOC_SCHEMA))
    writer.close()
    assert k == len(first), name
    stats_path.write_text(json.dumps(stats))
    tmp.rename(dst)
    return name, stats


def read_supervised(dst_dir: Path):
    """The Tatoeba training sentences and Claude's sentences, read the same way."""
    stats = {}
    for name in ("tatoeba_train", "claude_sentences"):
        src = cache("clean") / f"{name}.tsv"
        texts = [line.split("\t")[1] for line in src.read_text(encoding="utf-8").splitlines()
                 if line and not line.startswith("#")]
        rows = {c: [] for c in SENTENCE_SCHEMA.names}
        for text in texts:
            a = analyse(text)
            if a is None:
                continue
            for c, v in zip(SENTENCE_SCHEMA.names, (text,) + a):
                rows[c].append(v)
        pq.write_table(pa.table(rows, schema=SENTENCE_SCHEMA), dst_dir / f"{name}.parquet", compression="zstd")
        stats[name] = {"sentences": len(texts), "read": len(rows["sentence"])}
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    src_dir = cache("clean", "fineweb2")
    dst_dir = cache("readings", "fineweb2")
    names = sorted(p.stem for p in src_dir.glob("*.parquet"))
    start = time.time()
    totals, done = {}, 0
    with concurrent.futures.ProcessPoolExecutor(args.jobs, initializer=_init_worker) as pool:
        futures = [pool.submit(read_file, (src_dir, dst_dir, n)) for n in names]
        for fut in concurrent.futures.as_completed(futures):
            name, stats = fut.result()
            done += 1
            for key, v in stats.items():
                totals[key] = totals.get(key, 0) + v
            print(f"{time.strftime('%H:%M:%S')} {done}/{len(names)} {name}: {stats['targets']:,} targets "
                  f"({stats['no_reading']:,} without a sure reading)", flush=True)
    _init_worker()
    supervised = read_supervised(cache("readings"))
    summary = {"dictionary": DICTIONARY, "fineweb2": totals, "supervised": supervised,
               "minutes": round((time.time() - start) / 60, 1)}
    (MANIFESTS / "readings.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
