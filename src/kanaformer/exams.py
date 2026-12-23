"""The frozen test sets ("exams").

The exams were fixed before any training and are never trained on. `exams/SHA256SUMS`
holds their checksums, and every run checks them, so an accidental edit is caught.

| exam     | cases | what it is |
|----------|------:|------------|
| dev      | 1,000 | Tatoeba sentences; JIME's settings were tuned on these |
| test     | 1,000 | Tatoeba sentences kept for milestones |
| heldout  | 6,000 | Tatoeba sentences held out of kanaformer's training (JIME's shipped costs saw them) |
| everyday |   628 | everyday chat and work messages written by Claude Sonnet 5.5 |
| mozc     |   311 | Mozc's own top-1 regression checks |
| ajimee   |   200 | AJIMEE-Bench, the benchmark other neural converters publish scores on |
| anchors  |   306 | conversions JIME must keep right (romaji or kana input; JIME only) |

dev2, test2, heldout2 and everyday2 are second versions of the four whose readings were
machine-made: the same cases and answers, with readings as people type them (私 わたし, not
わたくし; 五分 ごふん, not ごぷん). See src/kanaformer/data/exam_readings.py. The first versions
stay frozen and are reported next to them.

`test`, `test2` and `ajimee` are milestone exams: score them for the baselines and at the end
of a stage, never to choose settings, or they stop measuring anything.
"""

import hashlib
import json
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from kanaformer.paths import EXAMS, cache

AJIMEE_URL = ("https://raw.githubusercontent.com/azooKey/AJIMEE-Bench/"
              "401666cd56d1a570c2021798b64b6da4396bfd45/JWTD_v2/v1/evaluation_items.json")
AJIMEE_FILE = "ajimee_jwtd_v2_v1.json"  # CC BY-SA 3.0, so kept in the cache, not in the repo

DEVELOPMENT = ["dev", "everyday", "mozc", "heldout", "dev2", "everyday2", "heldout2"]
MILESTONE = ["test", "ajimee", "test2"]
SECOND_VERSIONS = {"dev": "dev2", "test": "test2", "heldout": "heldout2", "everyday": "everyday2"}
ALL = DEVELOPMENT + MILESTONE + ["anchors"]


@dataclass
class Case:
    exam: str
    id: str
    reading: str  # what is typed: hiragana (romaji for some anchors)
    answers: list[str]  # acceptable outputs (a regular expression for mozc match checks)
    context: str = ""  # text before the cursor (AJIMEE only)
    check: str = "exact"  # exact | match | notmatch (the last two only in mozc)
    extra: dict = field(default_factory=dict)


def hiragana(text: str) -> str:
    """Katakana turned into hiragana; everything else unchanged."""
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in text)


def ajimee_path() -> Path:
    path = cache("exams") / AJIMEE_FILE
    if not path.exists():
        with urllib.request.urlopen(AJIMEE_URL, timeout=60) as r:
            data = r.read()
        path.write_bytes(data)
    return path


def files() -> dict[str, Path]:
    out = {name: EXAMS / f"{name}.tsv" for name in ALL if name != "ajimee"}
    out["ajimee"] = ajimee_path()
    return out


def verify() -> None:
    """Raises if an exam file is not byte for byte the frozen one."""
    sums = {}
    for line in (EXAMS / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        sums[name] = digest
    for name, path in files().items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if sums.get(path.name) != digest:
            raise SystemExit(f"exam {name} ({path}) does not match exams/SHA256SUMS; "
                             "exams are frozen and must not change")


def _tsv_rows(path: Path):
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("#") or not line.strip():
            continue
        yield n, line.split("\t")


def load(name: str) -> list[Case]:
    path = files()[name]
    if name == "ajimee":
        items = json.loads(path.read_text(encoding="utf-8"))
        return [Case(name, str(it["index"]), hiragana(it["input"]), list(it["expected_output"]),
                     context=it.get("context_text") or "") for it in items]
    if name == "mozc":
        kinds = {"Conversion Expected": "exact", "Conversion Match": "match",
                 "Conversion Not Match": "notmatch"}
        return [Case(name, f"{n}", key, [value], check=kinds[command], extra={"label": label})
                for n, (label, key, value, command, *_) in _tsv_rows(path)]
    return [Case(name, f"{n}", row[0], [row[1]]) for n, row in _tsv_rows(path)]


def never_train_on() -> set[str]:
    """Every exam sentence, for removing them (and copies of them) from training text."""
    out = set()
    for name in ALL:
        for case in load(name):
            if case.check == "exact":
                out.update(case.answers)
    for item in json.loads(files()["ajimee"].read_text(encoding="utf-8")):
        out.add(item["original_text"])
    out.discard("")
    return out
