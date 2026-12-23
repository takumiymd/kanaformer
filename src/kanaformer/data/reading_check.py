"""Which dictionary gives the readings people type? Scored on readings people checked.

Tatoeba's Japanese sentences carry furigana that its users correct by hand; those with an
editor (about 108,000) are the reference. Exam sentences are left out, and so are
sentences with digits or Latin letters (kanaformer keeps those as typed, Tatoeba spells
them out). Each dictionary reads the same sentences, with the corrections written in
readings.py and without them, and a reading counts only if it is the reference reading
character for character. (The corrections learned in reading_rules.py are measured there.)

With --words, the chosen dictionary reads every reference sentence and each word is
compared with the furigana over the same characters (where the word starts and ends at a
furigana boundary), to find words it reads wrongly again and again.

Usage:
    python -m kanaformer.data.reading_check [--sample 5000] [--seed 2026]
    python -m kanaformer.data.reading_check --words
"""

import argparse
import collections
import json
import random
import re
import sys
import time

import unidic_lite

from kanaformer import exams
from kanaformer.data.clean import normalize_for_match
from kanaformer.data.readings import KANJI, Reader, from_furigana, furigana_units
from kanaformer.paths import MANIFESTS, cache

DICTIONARIES = {
    "unidic-lite 1.0.8 (UniDic 2.1.2)": unidic_lite.DICDIR,
    "UniDic 3.1.0": str(cache("tools", "unidic-3.1.0", "unidic")),
    "UniDic cwj 2023.02": str(cache("tools", "unidic-cwj-202302")),
}
SPELLED_OUT = re.compile(r"[0-9A-Za-z０-９Ａ-Ｚａ-ｚ]")


def reference(sample, seed, marked=False):
    """[(text, reading)] from Tatoeba sentences whose furigana a person edited (with the
    marked text as a third item if marked is true)."""
    path = cache("raw", "tatoeba") / "transcriptions.csv"
    banned = {normalize_for_match(t) for t in exams.never_train_on()}
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) != 5 or parts[1] != "jpn" or parts[3] in ("", "\\N"):
            continue
        text, reading = from_furigana(parts[4])
        if SPELLED_OUT.search(text) or normalize_for_match(text) in banned:
            continue
        rows.append((text, reading, parts[4]) if marked else (text, reading))
    random.Random(seed).shuffle(rows)
    return rows[:sample], len(rows)


def word_check(dictionary):
    """Each word's reading against the furigana over the same characters."""
    from kanaformer.data.read import DICTIONARY
    rows, available = reference(None, 0, marked=True)
    reader = Reader(str(cache("tools", DICTIONARY)))
    compared = right = kanji_compared = kanji_right = 0
    wrong = collections.Counter()
    seen = collections.Counter()
    examples = collections.defaultdict(list)
    for text, _, marked in rows:
        words = reader.words(text)
        if words is None:
            continue
        units = furigana_units(marked)
        if "".join(u for u, _ in units) != text:
            continue
        at, pos = {0: 0}, 0
        for i, (u, _) in enumerate(units):
            pos += len(u)
            at[pos] = i + 1
        start = 0
        for surf, reading, _ in words:
            end = start + len(surf)
            if start in at and end in at:
                human = "".join(r for _, r in units[at[start]:at[end]])
                has_kanji = bool(KANJI.search(surf))
                compared += 1
                kanji_compared += has_kanji
                seen[surf] += has_kanji
                if human == reading:
                    right += 1
                    kanji_right += has_kanji
                else:
                    wrong[(surf, reading, human)] += 1
                    if len(examples[(surf, reading, human)]) < 2:
                        examples[(surf, reading, human)].append(text)
            start = end
    report = {"dictionary": DICTIONARY, "sentences": len(rows), "words_compared": compared,
              "words_right": round(right / compared, 4), "kanji_words_compared": kanji_compared,
              "kanji_words_right": round(kanji_right / kanji_compared, 4),
              "most_common_differences": [
                  {"word": s, "read": r, "furigana": h, "times": n, "of": seen[s], "example": examples[(s, r, h)][0]}
                  for (s, r, h), n in wrong.most_common(300)]}
    (MANIFESTS / "reading_words.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print(f"{compared:,} words compared: {100 * right / compared:.2f}% right; "
          f"{kanji_compared:,} with kanji: {100 * kanji_right / kanji_compared:.2f}% right", file=sys.stderr)
    for d in report["most_common_differences"][:80]:
        print(f"{d['times']:5} of {d['of']:5}  {d['word']:6} read {d['read']:10} furigana {d['furigana']:10} {d['example'][:40]}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sample", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--words", action="store_true", help="compare word by word with the chosen dictionary")
    args = ap.parse_args()
    if args.words:
        return word_check(None)

    rows, available = reference(args.sample, args.seed)
    print(f"{len(rows)} of {available} checked Tatoeba sentences", file=sys.stderr)
    results, readings, raw = {}, {}, {}
    for name, dicdir in DICTIONARIES.items():
        reader = Reader(dicdir)
        start = time.time()
        got = [reader.reading(text) for text, _ in rows]
        seconds = time.time() - start
        right = sum(g == r for g, (_, r) in zip(got, rows))
        missing = sum(g is None for g in got)
        readings[name] = got
        as_is = Reader(dicdir, corrected=False)
        raw_right = sum(as_is.reading(text) == r for text, r in rows)
        results[name] = {"right": right, "no_reading": missing, "sentences": len(rows),
                         "right_rate": round(right / len(rows), 4),
                         "right_rate_without_corrections": round(raw_right / len(rows), 4),
                         "sentences_per_second": round(len(rows) / seconds)}
        print(f"{name:34} {100 * right / len(rows):5.1f}% right ({100 * raw_right / len(rows):.1f}% without "
              f"corrections), {missing} with no reading, {len(rows) / seconds:,.0f} sentences/s", file=sys.stderr)
    # Where the dictionaries disagree, who is right?
    names = list(DICTIONARIES)
    who = collections.Counter()
    examples = collections.defaultdict(list)
    for i, (text, ref) in enumerate(rows):
        got = {n: readings[n][i] for n in names}
        if len(set(got.values())) == 1:
            continue
        key = " / ".join(n.split(" ")[0] + ("+" if got[n] == ref else "-") for n in names)
        who[key] += 1
        if len(examples[key]) < 6:
            examples[key].append({"text": text, "reference": ref, **got})
    report = {"reference": "Tatoeba furigana with an editor, export of 2026-12-17", "available": available,
              "sample": len(rows), "seed": args.seed, "results": results,
              "disagreements": dict(who.most_common()), "examples": examples}
    (MANIFESTS / "reading_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("results", "disagreements")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
