"""Stage 2: turn the downloaded web text into clean Japanese sentences.

For every FineWeb-2 file in <cache>/raw/fineweb2 this writes <cache>/clean/fineweb2/<file>.parquet,
one row per kept document with its sentences in order. A sentence that is dropped leaves a
gap (null) in its place, so later stages never treat the text on either side as one
passage. A second pass over all files writes two masks per file, in sentence order:
<file>.first.npy marks the first copy of every sentence, so repeated boilerplate is learned
once, and <file>.examcopy.npy marks copies of exam sentences, which must not be used at all.

What is dropped, and why:
- documents from Wikipedia or its mirrors (kanaformer does not train on Wikipedia, so the
  model can stay MIT; AJIMEE-Bench is also made from Wikipedia)
- sentences with characters a Japanese user would not type through an input method
  (emoji, decorative symbols, URLs), shorter than 4 or longer than 120 characters, with
  long runs of one character, or that are mostly a list of nouns
- anything taken from an exam (exams/, AJIMEE-Bench), so no exam can be learned by heart.
  Texts are compared without punctuation or spaces, against every exam text at once:
  - a sentence that is an exam text of 8 or more characters, or contains a whole exam
    sentence of 20 or more, is a copy and always goes;
  - a sentence that contains a shorter exam text (8 to 19 characters), shares 20 characters
    in a row with a longer one, or is one of under 8, goes too, unless that exam text is a
    stock phrase: found more than 10 times in the sample (ありがとうございます,
    させていただきます, こちらをご覧下さい). No model can avoid those, and removing them
    would remove ordinary Japanese. The stock phrases are listed in manifests/clean.json.

The Tatoeba training sentences (JIME's split, minus the held-out exam) and Claude's
sentences from JIME's training data go through the same exam check into <cache>/clean/.

Usage:
    python -m kanaformer.data.clean [--jobs 12]
"""

import argparse
import concurrent.futures
from array import array
import hashlib
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from kanaformer import exams, paths
from kanaformer.paths import MANIFESTS, cache

MIN_CHARS, MAX_CHARS = 4, 120
GRAM = 20  # shared run that counts as a copy
CONTAINED = 8  # exam sentences at least this long are also caught inside longer ones
COMMON = 10  # an exam sentence copied more often than this in the sample is a stock phrase

WIKI_HOSTS = ("wikipedia.org", "wikiwand.com", "wikiwand.net")
WIKI_PATHS = ("weblio.jp/wkpja/",)  # Weblio's copy of Japanese Wikipedia

HIRAGANA = re.compile(r"[ぁ-ゖ]")
KANJI = r"一-鿿々〆〇"
ALLOWED = re.compile(
    rf"^[ぁ-ゖゝゞァ-ヺーヽヾ{KANJI}"
    r"、。！？!?「」『』（）()・…〜ー"
    r"0-9A-Za-z０-９Ａ-Ｚａ-ｚ％%＆&＋+－\-／/：:．.，,]+$")
RUN = re.compile(r"(.)\1{3,}")
SPLIT = re.compile(r"(?<=[。！？!?])(?=[^」』）)。！？!?])")
NORMALIZE_DROP = re.compile(r"[、。！？!?「」『』（）()・…〜\s,.]")
HALF_KATAKANA = re.compile(r"[ｦ-ﾟ]+")
SCHEMA = pa.schema([("id", pa.string()), ("dump", pa.string()), ("host", pa.string()),
                    ("sentences", pa.list_(pa.string()))])


def normalize_for_match(text):
    return NORMALIZE_DROP.sub("", text)


def tidy(sentence):
    """Half-width katakana to full width; the rest unchanged."""
    return HALF_KATAKANA.sub(lambda m: unicodedata.normalize("NFKC", m.group()), sentence.strip())


def is_typable(s):
    if not MIN_CHARS <= len(s) <= MAX_CHARS or not ALLOWED.match(s) or RUN.search(s):
        return False
    hira = len(HIRAGANA.findall(s))
    return hira >= 0.1 * len(s) or len(s) <= 15


class ExamCheck:
    """Which exam sentence (if any) a sentence is, contains, or copies 20 characters of."""

    def __init__(self):
        self.texts = sorted({normalize_for_match(t) for t in exams.never_train_on()} - {""})
        self.whole, self.grams, self.gram_all, self.by_start = {}, {}, {}, {}
        for i, t in enumerate(self.texts):
            if len(t) >= MIN_CHARS:
                self.whole[t] = i
            for j in range(len(t) - GRAM + 1):
                self.grams.setdefault(t[j:j + GRAM], i)
                self.gram_all.setdefault(t[j:j + GRAM], []).append(i)
            if CONTAINED <= len(t) < GRAM:  # longer ones are caught by their 20-character runs
                self.by_start.setdefault(t[:CONTAINED], []).append((t, i))

    def match(self, sentence):
        """The index of the exam text in self.texts, or -1."""
        s = normalize_for_match(sentence)
        if s in self.whole:
            return self.whole[s]
        for j in range(len(s) - CONTAINED + 1):
            hit = self.grams.get(s[j:j + GRAM])
            if hit is not None:
                return hit
            for t, i in self.by_start.get(s[j:j + CONTAINED], ()):
                if s.startswith(t, j):
                    return i
        return -1

    def hits(self, sentence):
        """Every exam text the sentence matches, as {index: is a copy of it}."""
        s = normalize_for_match(sentence)
        found = {}
        i = self.whole.get(s)
        if i is not None:
            found[i] = len(s) >= CONTAINED
        for j in range(len(s) - CONTAINED + 1):
            for i in self.gram_all.get(s[j:j + GRAM], ()):
                if i not in found:
                    found[i] = self.texts[i] in s  # the whole exam sentence is in it
            for t, i in self.by_start.get(s[j:j + CONTAINED], ()):
                if i not in found and s.startswith(t, j):
                    found[i] = False  # a phrase of 8 to 19 characters used in a longer sentence
        return found


def exam_verdict(found, common):
    """Why a sentence with these exam hits must go ("copy" or "rare"), or None to keep it."""
    if any(found.values()):
        return "copy"
    if any(not common[i] for i in found):
        return "rare"
    return None


def host_of(url):
    try:
        return url.split("/", 3)[2].lower()
    except IndexError:
        return ""


def is_wikipedia(url):
    host = host_of(url)
    return host.endswith(WIKI_HOSTS) or any(p in url for p in WIKI_PATHS)


def sentence_hash(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


_check = None


def _init_worker():
    global _check
    _check = ExamCheck()


def clean_file(src: Path, dst_dir: Path):
    dst = dst_dir / src.name
    if dst.exists() and (dst_dir / (src.stem + ".exam.npy")).exists():
        return src.stem, json.loads((dst_dir / (src.stem + ".stats.json")).read_text())
    stats = dict(documents=0, wikipedia=0, empty=0, kept_documents=0, sentences=0,
                 kept=0, untypable=0, exam_matches=0, chars=0)
    hashes, exam_ids = array("Q"), array("i")
    tmp = dst.with_suffix(".parquet.part")
    writer = pq.ParquetWriter(tmp, SCHEMA, compression="zstd")
    # A batch at a time, so a worker needs a few hundred MB, not the whole file in memory.
    for batch in pq.ParquetFile(src).iter_batches(batch_size=2000, columns=["text", "id", "dump", "url"]):
        cols = batch.to_pydict()
        ids, dumps, hosts, docs = [], [], [], []
        for text, doc_id, dump, url in zip(cols["text"], cols["id"], cols["dump"], cols["url"]):
            stats["documents"] += 1
            if is_wikipedia(url):
                stats["wikipedia"] += 1
                continue
            out = []
            for line in text.split("\n"):
                for raw in SPLIT.split(line):
                    s = tidy(raw)
                    if not s:
                        continue
                    stats["sentences"] += 1
                    if not is_typable(s):
                        stats["untypable"] += 1
                        if out and out[-1] is not None:
                            out.append(None)
                        continue
                    hit = _check.match(s)
                    stats["exam_matches"] += hit >= 0
                    out.append(s)
                    hashes.append(sentence_hash(s))
                    exam_ids.append(hit)
                    stats["kept"] += 1
                    stats["chars"] += len(s)
            while out and out[-1] is None:
                out.pop()
            if not any(out):
                stats["empty"] += 1
                continue
            stats["kept_documents"] += 1
            ids.append(doc_id)
            dumps.append(dump)
            hosts.append(host_of(url))
            docs.append(out)
        if ids:
            writer.write_table(pa.table({"id": ids, "dump": dumps, "host": hosts, "sentences": docs},
                                        schema=SCHEMA))
    writer.close()
    np.save(dst_dir / (src.stem + ".hashes.npy"), np.frombuffer(hashes, dtype=np.uint64))
    np.save(dst_dir / (src.stem + ".exam.npy"), np.frombuffer(exam_ids, dtype=np.int32))
    (dst_dir / (src.stem + ".stats.json")).write_text(json.dumps(stats))
    tmp.rename(dst)
    return src.stem, stats


def mark_first_copies(dst_dir: Path, names, slices=8):
    """Writes <file>.first.npy: True where a sentence is the first copy of its text.

    Works on one slice of the hash space at a time (by the top bits of the hash), so it never
    holds more than about an eighth of all hashes in memory.
    """
    arrays = [np.load(dst_dir / f"{n}.hashes.npy", mmap_mode="r") for n in names]
    offsets = np.cumsum([0] + [len(a) for a in arrays])
    keep = [np.zeros(len(a), dtype=bool) for a in arrays]
    shift = np.uint64(64 - int(np.log2(slices)))
    for part in range(slices):
        hashes, where = [], []
        for i, a in enumerate(arrays):
            idx = np.flatnonzero((a >> shift) == part)
            hashes.append(np.asarray(a[idx]))
            where.append(idx + offsets[i])
        hashes, where = np.concatenate(hashes), np.concatenate(where)
        _, first = np.unique(hashes, return_index=True)  # first copy in file order
        firsts = where[first]
        file_of = np.searchsorted(offsets, firsts, side="right") - 1
        for i in np.unique(file_of):
            keep[i][firsts[file_of == i] - offsets[i]] = True
        del hashes, where, first, firsts, file_of
    for n, k in zip(names, keep):
        np.save(dst_dir / f"{n}.first.npy", k)
    total = int(offsets[-1])
    return int(sum(k.sum() for k in keep)), total


def _exam_hits_in_file(args):
    """[(position, {index: is a copy}), ...] for the sentences of one file that matched an exam."""
    dst_dir, name = args
    ids = np.load(dst_dir / f"{name}.exam.npy")
    wanted = set(np.flatnonzero(ids >= 0).tolist())
    out, k = [], 0
    if wanted:
        for batch in pq.ParquetFile(dst_dir / f"{name}.parquet").iter_batches(columns=["sentences"]):
            for doc in batch.column(0).to_pylist():
                for s in doc:
                    if s is None:
                        continue
                    if k in wanted:
                        out.append((k, _check.hits(s)))
                    k += 1
        assert k == len(ids), name
    return name, len(ids), out


def mark_exam_copies(dst_dir: Path, names, check: ExamCheck, jobs: int):
    """Writes <file>.examcopy.npy; returns which exam texts are stock phrases, and counts."""
    with concurrent.futures.ProcessPoolExecutor(jobs, initializer=_init_worker) as pool:
        results = list(pool.map(_exam_hits_in_file, [(dst_dir, n) for n in names]))
    counts = np.zeros(len(check.texts), dtype=np.int64)
    for _, _, hits in results:
        for _, found in hits:
            for i in found:
                counts[i] += 1
    common = counts > COMMON
    why = {"copy": 0, "rare": 0}
    for name, size, hits in results:
        copy = np.zeros(size, dtype=bool)
        for k, found in hits:
            reason = exam_verdict(found, common)
            if reason:
                copy[k] = True
                why[reason] += 1
        np.save(dst_dir / f"{name}.examcopy.npy", copy)
    stock = sorted(((int(counts[i]), check.texts[i]) for i in np.flatnonzero(common)), reverse=True)
    return common, {"exam_texts": len(check.texts), "exam_texts_seen": int((counts > 0).sum()),
                    "sentences_matching_an_exam": sum(len(h) for _, _, h in results),
                    "dropped_as_copies": why["copy"], "dropped_as_rare_overlap": why["rare"],
                    "stock_phrases": len(stock),
                    "stock_phrase_list": [f"{c} {t}" for c, t in stock]}


def clean_supervised(check: ExamCheck, common):
    """Tatoeba training sentences and Claude's sentences, exam-checked, to <cache>/clean/."""
    out_dir = cache("clean")
    sources = {
        # JIME's Tatoeba split of the export of 2026-12-12, made with JIME's
        # tools/build_eval_corpus.py --train (JIME's eval/README.md); its last 6,000 lines are
        # exams/heldout.tsv and are left out here.
        "tatoeba_train.tsv": (cache("downloads") / "tatoeba_train.tsv", 6000),
        "claude_sentences.tsv": (paths.jime() / "training" / "claude_sentences.tsv", 0),
    }
    stats = {}
    for name, (path, drop_tail) in sources.items():
        lines = [line for line in path.read_text(encoding="utf-8").splitlines()
                 if line and not line.startswith("#")]
        if drop_tail:
            lines = lines[:-drop_tail]
        kept = [line for line in lines if exam_verdict(check.hits(line.split("\t")[1]), common) is None]
        (out_dir / name).write_text("\n".join(kept) + "\n", encoding="utf-8")
        source = paths.shown(path)
        stats[name] = {"source": source, "lines": len(lines), "kept": len(kept)}
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()

    src_dir = cache("raw", "fineweb2")
    dst_dir = cache("clean", "fineweb2")
    files = sorted(src_dir.glob("*.parquet"))
    start = time.time()
    totals, done = {}, 0
    with concurrent.futures.ProcessPoolExecutor(args.jobs, initializer=_init_worker) as pool:
        futures = [pool.submit(clean_file, f, dst_dir) for f in files]
        for fut in concurrent.futures.as_completed(futures):
            name, stats = fut.result()
            done += 1
            for k, v in stats.items():
                totals[k] = totals.get(k, 0) + v
            print(f"{time.strftime('%H:%M:%S')} {done}/{len(files)} {name}: {stats['kept']:,} sentences kept "
                  f"of {stats['sentences']:,}", flush=True)
    names = [f.stem for f in files]
    first, total = mark_first_copies(dst_dir, names)
    totals.update(unique_sentences=first, sentence_copies=total - first)
    check = ExamCheck()
    common, overlap = mark_exam_copies(dst_dir, names, check, args.jobs)
    supervised = clean_supervised(check, common)
    summary = {"fineweb2": totals, "exam_overlap": overlap, "supervised": supervised,
               "rules": {"min_chars": MIN_CHARS, "max_chars": MAX_CHARS, "exam_gram": GRAM,
                         "exam_contained": CONTAINED, "exam_stock_phrase_over": COMMON,
                         "wikipedia_hosts": WIKI_HOSTS + WIKI_PATHS},
               "minutes": round((time.time() - start) / 60, 1)}
    (MANIFESTS / "clean.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
