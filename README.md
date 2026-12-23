# Kanaformer

Neural kana-kanji conversion, trained from scratch.

Kanaformer reads the kana you type, and the text before the cursor, and writes the Japanese
you meant. It was made for [JIME](https://github.com/takumiymd/jime), a Japanese input method
for Linux, but isn't tied to it: anything that turns kana into Japanese can use it, such as
another input method, a keyboard app, or a tool that rewrites kana-only text. A command to
run it on its own, and the final model with a model card, come with stage 9.

**Goal:** an open-source Japanese converter as accurate as the best ones today, that runs
offline on a laptop CPU in under 20 ms per conversion, without sending anything anywhere.

Progress is in [STATUS.md](STATUS.md), and scores on Kanaformer's exams in
[results/README.md](results/README.md).

Kanaformer builds on other people's work: FineWeb-2 and Tatoeba for its text, MeCab and
UniDic for its readings, Mozc's regression checks and azooKey's AJIMEE-Bench among its exams,
and the open neural converters [mitsume](https://github.com/sizumita/mitsume-engine),
[karukan](https://github.com/togatoga/karukan) and
[Zenzai](https://github.com/azooKey/AzooKeyKanaKanjiConverter), which showed how well a small
model can convert and set the bar it is measured against.

## How it works

1. **It reads the kana.** A general language model only sees finished text. Kanaformer is
   given the reading, so it learns readings too: 四日 is never よんか.
2. **One character at a time.** Kana in, characters out, from a set of about 3,600 (kanji,
   kana, Latin letters, digits, punctuation). It never meets a word it cannot spell.
3. **A teacher and a student.** A large model (112M parameters, chosen in stage 4) trains for
   weeks on the GPU; a small one (20–30M) learns to copy it, and only the small one ships, as
   8-bit weights.
4. **JIME stays in charge of your words.** Kanaformer ranks JIME's candidates and proposes
   its own, but words you taught JIME and terms you typed in English are never overridden.

## Stages

| stage | what | takes | status |
|---|---|---|---|
| 0. Setup | repository, frozen exams, scoring | | done |
| 1. Baselines | JIME, Mozc, mitsume, karukan and Zenzai on the same exams | hours | done |
| 2. Data | download web text, clean it, remove exam sentences | an hour | done |
| 3. Readings | kana readings as people type them, and the character set | hours (CPU) | done |
| 4. Trials | the model and training code; small versions to choose the design | overnight | done |
| 5. Teacher | the large model's long training run | 4 weeks (GPU) | running since 2026-12-20 |
| 6. Lessons | learn from JIME's mistakes and Claude's sentences | hours | |
| 7. Student | the small, fast model that ships, in 8 bits | a day or two | |
| 8. Into JIME | Rust code that runs it inside JIME, and rules so it never overrides your own words | | done with the trial model (JIME 0.9.0) |
| 9. Release | final exams, licences, model card | | |

## Commands

Everything big goes to `~/.cache/kanaformer` (or `$KANAFORMER_HOME`).

```sh
make venv        # Python environment (uses uv)
make exams       # list the exams and check they are unchanged
make converters  # build mitsume, karukan and Zenzai at the measured versions
make baselines   # score every converter (hours); see src/kanaformer/converters/
make download    # the FineWeb-2 sample (about 16 GB)
make clean-data  # clean sentences from it
make readings    # kana readings for every sentence, and the character set (about 2 hours)
make trials      # small models that choose the design, in the background (overnight)
make teacher     # stage 5: the four-week run, in the background
make progress    # what is training, and the scores so far
make pause       # save and stop; make trials or make teacher continues
make card        # measure the GPU's speed
```

JIME comes from a checkout next to this one (`../jime`, or `$KANAFORMER_JIME`): `make baselines`
runs its release build, and `make clean-data` reads its training sentences and its Tatoeba split,
`<cache>/downloads/tatoeba_train.tsv` (from JIME's `tools/build_eval_corpus.py`).

Two stage 3 steps ran once and their output is kept in the repository:
`python -m kanaformer.data.reading_rules` learned `src/kanaformer/data/reading_rules.json`
from Tatoeba's checked furigana, and `python -m kanaformer.data.exam_readings` wrote the
second versions of the exams.

`kanaformer baseline NAME [EXAM...]` scores one converter; `kanaformer report` rewrites
`results/README.md`. `python -m kanaformer.export RUN OUT.bin` writes a trained model in 8 bits
for JIME (`src/kanaformer.rs` there runs it).

## Layout

| path | what |
|---|---|
| `exams/` | the frozen test sets and their rules ([exams/README.md](exams/README.md)) |
| `results/` | scores of every converter, one JSON file each, and the summary table |
| `manifests/` | what exactly was downloaded and kept, so every step can be repeated |
| `src/kanaformer/` | the Python package: exams, scoring, converters, data pipeline |
| `tools/baselines/` | build scripts for the converters it is compared with |
| `tests/` | checks of the exams, the scoring, the cleaning rules and the readings (`python -m pytest tests`) |

## Data, licences and privacy

Training text: a sample of FineWeb-2's Japanese web text (ODC-By), Tatoeba sentences
(CC BY 2.0 FR), and sentences written by Claude for this project. Japanese Wikipedia
(CC BY-SA) is left out so the models can be MIT. Every source and the credit it asks for is in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

Kanaformer's code and models are released under the [MIT License](LICENSE) by Takumi Yamada.

Kanaformer never reads your JIME typing history and sends nothing anywhere. It only uses the
network to download the public data and the converters it is compared with.
