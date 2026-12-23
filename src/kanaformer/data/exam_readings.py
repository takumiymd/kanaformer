"""Second versions of the exams whose readings were machine-made: readings as people type them.

The first versions (dev, test, heldout, everyday) took their readings from MeCab with
unidic-lite and nothing else, so every 私 is わたくし, 何を is なんを and 四日 is よんか.
The second versions keep every case and every answer and change only the readings:

- a Tatoeba sentence whose furigana a Tatoeba user checked gets that reading;
- any other sentence gets kanaformer's own reading (UniDic 2023.02 with the corrections
  in readings.py and reading_rules.json), the rules the training text was read with.

The first versions stay, frozen, and are reported next to these until they are retired.
Mozc's checks, AJIMEE and the anchors were read by people and need no second version.

Usage:
    python -m kanaformer.data.exam_readings      # writes exams/<name>2.tsv once
"""

import collections
import json
import sys

from kanaformer.data import reading_rules
from kanaformer.data.read import DICTIONARY
from kanaformer.data.readings import TYPABLE, Reader, from_furigana
from kanaformer.paths import EXAMS, MANIFESTS, cache

FIRST_VERSIONS = ["dev", "test", "heldout", "everyday"]


def checked_furigana():
    """{text: reading} for Tatoeba sentences whose furigana a user edited."""
    out = {}
    for line in (cache("raw", "tatoeba") / "transcriptions.csv").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) == 5 and parts[1] == "jpn" and parts[3] not in ("", "\\N"):
            text, reading = from_furigana(parts[4])
            if TYPABLE.match(reading):
                out.setdefault(text, reading)
    return out


def main() -> int:
    human = checked_furigana()
    reader = Reader(str(cache("tools", DICTIONARY)), reading_rules.load())
    report = {}
    for name in FIRST_VERSIONS:
        src, dst = EXAMS / f"{name}.tsv", EXAMS / f"{name}2.tsv"
        if dst.exists():
            raise SystemExit(f"{dst} exists; exams are frozen once written")
        out, counts, changes = [], collections.Counter(), []
        for line in src.read_text(encoding="utf-8").splitlines():
            if line.startswith("#") or not line.strip():
                out.append(line)
                continue
            old, answer = line.split("\t", 1)
            if answer in human:
                new, source = human[answer], "checked furigana"
            else:
                new, source = reader.reading(answer), "kanaformer's reading"
                if new is None:
                    new, source = old, "first version (no sure reading)"
            counts[source] += 1
            counts["changed"] += new != old
            if new != old and len(changes) < 12:
                changes.append(f"{old} -> {new}  ({answer})")
            out.append(f"{new}\t{answer}")
        header = (f"# second version of {name}.tsv: the same cases with readings as people type them "
                  "(src/kanaformer/data/exam_readings.py)")
        dst.write_text(header + "\n" + "\n".join(out) + "\n", encoding="utf-8")
        report[name + "2"] = {"cases": sum(v for k, v in counts.items() if k != "changed"),
                              **counts, "examples": changes}
        print(f"{name}2: {dict(counts)}", file=sys.stderr)
    (MANIFESTS / "exam_readings.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
