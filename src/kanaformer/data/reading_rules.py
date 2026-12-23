"""Reading corrections learned from readings people checked.

MeCab with UniDic reads each short word on its own, so it misses what the words around it
decide: voicing in compounds (腕時計 うでどけい, 誕生日 たんじょうび) and counters (一階 いっかい,
一杯 いっぱい, 一度 いちど). Tatoeba's furigana, checked by people, show what is typed. For each
kanji word MeCab reads as R, this counts what the furigana say when

    prev   the word before is a given content word      誕生 + 日 (にち)         -> び
    next   the word after is a given content word       一 (いっ) + 度           -> いち
    kind   the word before is a common noun, and the    時計 (とけい) after a noun -> どけい
           furigana differ from R only in voicing

(a content word has a kanji, katakana or a digit). A context becomes a rule when it was seen
at least `min_seen` times and the furigana agree on one reading at least `share` of the time.
Where a prev and a next rule both apply, the one whose furigana agreed more decides; a kind
rule applies only where neither does. Exam sentences are never learned from.

Rules from other contexts were tried and left out. Tatoeba is short everyday sentences and
the training text is mostly the web, where words often mean something else: learned from
Tatoeba, "額 after の is ひたい" and "市場 is いちば" turn 借金の額 and 市場予測 wrong. A
particle, a part of speech or the word alone says too little about which sense is meant.
The few such rules that were right everywhere (本当 ほんと -> ほんとう and others) are written
by hand in readings.py instead.

The thresholds were chosen by two-fold cross-validation on the checked sentences (the most
cautious within 0.1 points of the best), and reading_rules.json was then learned from all.

Usage:
    python -m kanaformer.data.reading_rules            # cross-validate, then write the rules
"""

import collections
import json
import re
import sys
import zlib
from pathlib import Path

from kanaformer.data.readings import (COUNTERS, DIGIT_KANJI, FIXED_BEFORE, KANJI, NUMERAL, TYPABLE, aligned,
                                      furigana_units)

RULES_FILE = Path(__file__).with_name("reading_rules.json")
MIN_SEEN = (3, 5, 10)
SHARES = (0.6, 0.75, 0.9)
CONTENT = re.compile(r"[一-鿿々〆ヶァ-ヺ0-9０-９]")
VOICED = dict(zip("かきくけこさしすせそたちつてとはひふへほ", "がぎぐげござじずぜぞだぢづでどばびぶべぼ"))
HALF_VOICED = dict(zip("はひふへほ", "ぱぴぷぺぽ"))
VOICING_PAIRS = {p for table in (VOICED, HALF_VOICED) for x, y in table.items() for p in ((x, y), (y, x))}


def voicing_only(a: str, b: str) -> bool:
    """b is a with only its first kana voiced or unvoiced: とけい / どけい, ごみ / こみ."""
    return len(a) == len(b) > 0 and a[1:] == b[1:] and (a[0], b[0]) in VOICING_PAIRS


def contexts(words, i):
    """The contexts of word i that rules may use, as (kind of context, word, reading, context).
    Numbers next to counters are left to the rules in readings.py (Tatoeba's furigana have
    何杯 as なんはい; it is なんばい)."""
    surf, reading, _ = words[i]
    if counted(words, i):
        return []
    out = []
    if i and CONTENT.search(words[i - 1][0]):
        out.append(("prev", surf, reading, words[i - 1][0]))
    if i + 1 < len(words) and CONTENT.search(words[i + 1][0]):
        out.append(("next", surf, reading, words[i + 1][0]))
    if i and words[i - 1][2] == "名詞":
        out.append(("kind", surf, reading, "N"))
    return out


def counted(words, i):
    """Word i is a counter after a number, or a number before a counter."""
    surf = words[i][0]
    if surf in COUNTERS or surf in FIXED_BEFORE:
        return i > 0 and (bool(NUMERAL.match(words[i - 1][0])) or words[i - 1][0] in DIGIT_KANJI)
    if NUMERAL.match(surf):
        return i + 1 < len(words) and (words[i + 1][0] in COUNTERS or words[i + 1][0] in FIXED_BEFORE)
    return False


class Rules:
    def __init__(self, table: dict):
        self.table = table  # {context: (reading, share of the furigana that agreed)}

    def apply(self, words):
        out = list(words)
        for i, (surf, reading, pos) in enumerate(words):
            if not KANJI.search(surf):
                continue
            keys = contexts(words, i)
            found = [self.table[k] for k in keys if k[0] != "kind" and k in self.table]
            found = found or [self.table[k] for k in keys if k[0] == "kind" and k in self.table]
            if found:
                out[i] = (surf, max(found, key=lambda rule: rule[1])[0], pos)
        return out

    def to_json(self):
        rows = sorted([*k, *v] for k, v in self.table.items())
        return '{"rules": [\n' + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]}\n"


def load() -> Rules:
    rows = json.loads(RULES_FILE.read_text(encoding="utf-8"))["rules"]
    return Rules({tuple(r[:4]): (r[4], r[5]) for r in rows})


def count(examples):
    """{context: Counter(furigana reading)} over (words, furigana per word) examples."""
    counts = collections.defaultdict(collections.Counter)
    for words, human in examples:
        for i, (surf, _, _) in enumerate(words):
            if human[i] is None or not KANJI.search(surf):
                continue
            for key in contexts(words, i):
                counts[key][human[i]] += 1
    return counts


def learn(counts, min_seen, share) -> Rules:
    table = {}
    for key, c in counts.items():
        total = sum(c.values())
        if total < min_seen:
            continue
        best, n = c.most_common(1)[0]
        if n < share * total or not TYPABLE.match(best):
            continue
        if key[0] == "kind" and best != key[2] and not voicing_only(key[2], best):
            continue
        table[key] = (best, round(n / total, 3))
    # Rules that keep MeCab's reading matter only for words some rule changes.
    changed = {k[1:3] for k, (best, _) in table.items() if best != k[2]}
    return Rules({k: v for k, v in table.items() if k[1:3] in changed})


def score(rules, examples):
    words_right = words_all = sent_right = 0
    for words, human, reference in examples:
        fixed = rules.apply(words) if rules else words
        for (surf, r, _), h in zip(fixed, human):
            if h is not None and KANJI.search(surf):
                words_all += 1
                words_right += r == h
        sent_right += "".join(r for _, r, _ in fixed) == reference
    return words_right / words_all, sent_right / len(examples)


def examples():
    """(words read with the hand rules only, furigana per word, whole reference reading, text)
    for every checked Tatoeba sentence that is not an exam."""
    from kanaformer.data.read import DICTIONARY
    from kanaformer.data.reading_check import reference
    from kanaformer.data.readings import Reader
    from kanaformer.paths import cache
    reader = Reader(str(cache("tools", DICTIONARY)))
    out = []
    for text, ref, marked in reference(None, 0, marked=True)[0]:
        words = reader.words(text)
        units = furigana_units(marked)
        if words is not None and "".join(t for t, _ in units) == text:
            out.append((words, aligned(words, units), ref, text))
    return out


def main() -> int:
    from kanaformer.paths import MANIFESTS
    data = examples()
    a = [e for e in data if zlib.crc32(e[3].encode()) % 2 == 0]
    b = [e for e in data if zlib.crc32(e[3].encode()) % 2 == 1]
    print(f"{len(data):,} checked sentences, folds of {len(a):,} and {len(b):,}", file=sys.stderr)
    base = [score(None, [e[:3] for e in fold]) for fold in (a, b)]
    base = (sum(x for x, _ in base) / 2, sum(y for _, y in base) / 2)
    print(f"{'no learned rules':24} kanji words {100 * base[0]:.2f}%  sentences {100 * base[1]:.2f}%",
          file=sys.stderr)
    counts = [count((w, h) for w, h, _, _ in fold) for fold in (a, b)]
    results = {}
    for min_seen in MIN_SEEN:
        for share in SHARES:
            got = [score(learn(counts[k], min_seen, share), [e[:3] for e in (b, a)[k]]) for k in (0, 1)]
            words, sents = sum(x for x, _ in got) / 2, sum(y for _, y in got) / 2
            results[(min_seen, share)] = (words, sents)
            print(f"seen>={min_seen:<3} share>={share:<5}      kanji words {100 * words:.2f}%  "
                  f"sentences {100 * sents:.2f}%", file=sys.stderr)
    # The most cautious setting within a tenth of a point of the best: rules learned from
    # Tatoeba are applied to web text, where a cautious rule is less often a wrong one.
    best = max(sents for _, sents in results.values())
    min_seen, share = max(k for k, (_, sents) in results.items() if sents >= best - 0.001)
    rules = learn(count((w, h) for w, h, _, _ in data), min_seen, share)
    RULES_FILE.write_text(rules.to_json(), encoding="utf-8")
    report = {"checked_sentences": len(data),
              "without_rules": {"kanji_words": round(base[0], 4), "sentences": round(base[1], 4)},
              "cross_validated": {f"seen>={k[0]} share>={k[1]}": {"kanji_words": round(v[0], 4),
                                                                   "sentences": round(v[1], 4)}
                                  for k, v in results.items()},
              "chosen": {"min_seen": min_seen, "share": share}, "rules": len(rules.table)}
    (MANIFESTS / "reading_rules.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"chose seen>={min_seen}, share>={share}: {len(rules.table):,} rules in {RULES_FILE.name}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
