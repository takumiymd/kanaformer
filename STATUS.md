# Status

Where Kanaformer is, stage by stage, and the numbers behind each decision. Last updated:
2026-12-22.

The exams (dev2, test2, AJIMEE and so on) are described in [exams/README.md](exams/README.md),
and every score is in [results/README.md](results/README.md). `<cache>` is the cache folder,
`~/.cache/kanaformer` or `$KANAFORMER_HOME`. "Checked sentences" are the Tatoeba sentences and
the sentences written by Claude: clean everyday text, unlike web pages, and few of them.

## Stage 0: setup

Repository, MIT licence, Python package (`make venv`), seven frozen exams with checksums
(`make exams`), and scoring that reproduces JIME's own numbers exactly.

## Stage 1: baselines

JIME (several builds), Mozc, mitsume-v1, karukan and Zenzai, built from source at pinned
commits and scored on the same exams. What mattered for the design:

- On short everyday sentences the best converters are close (dev 93–94%, everyday 91–95%).
  JIME with its language model is already among them, so doing clearly better there is hard.
- On AJIMEE (pieces of long Wikipedia sentences) mitsume-v1-medium gets 95.0% and JIME 36%.
  A converter that reads context and does not need a sentence start does well there.
- At the size JIME can ship, the strongest is mitsume-v1-xsmall: 27.6M parameters, 89.0%
  on AJIMEE, 92.2% on dev, 89.8% on everyday.

## Stage 2: data

A FineWeb-2 sample (8,890 row groups from all 175 Japanese files, 8.9M documents, 16 GB;
`manifests/fineweb2.json`) in `<cache>/raw/fineweb2/`, cleaned into sentences in
`<cache>/clean/` (15 GB; `manifests/clean.json`):

| | |
|---|---:|
| documents | 8,890,000 |
| from Wikipedia or its mirrors, removed | 7,046 |
| sentences | 412.6M |
| kept (typable, 4–120 characters) | 290.9M (8.7 billion characters) |
| of those, different sentences | 241.3M |
| exam copies and rare exam overlaps, to leave out | 256,695 |
| Tatoeba training sentences kept | 223,366 of 223,536 |
| Claude sentences from JIME's training data kept | 24,598 of 24,603 |

Each `clean/fineweb2/<file>.parquet` keeps every document's sentences in order, with a gap
(null) where one was dropped. Two masks per file, in sentence order, say what stage 3 may use:
`<file>.first.npy` (the first copy of each sentence) and `<file>.examcopy.npy` (taken from an
exam: never used, not even as the text before the cursor). The exam rule is at the top of
`src/kanaformer/data/clean.py`; 416 exam texts are common enough on the web (ありがとうございます)
that sentences merely using them stay, listed in `manifests/clean.json`.

## Stage 3: readings (2026-12-17 and 18)

What a person types for each training sentence, word by word:

- **Dictionary**: MeCab with UniDic cwj 2023.02 (`make readings` downloads it). Scored on the
  furigana Tatoeba's users checked by hand (99,237 sentences, never an exam): all three
  dictionaries tried read about 81% of sentences right as they come, 94–95% with the
  corrections below, 2023.02 best (`manifests/reading_check.json`).
- **Corrections written by hand** (`src/kanaformer/data/readings.py`): forms people type
  (私 わたし, 本当 ほんとう, 何を なにを, 日本 にほん, 言う いう), a compound's voiced form only
  after something it joins (隅田川 すみだがわ but 頭から川に かわ; 寝不足 ねぶそく but が不足 ふそく),
  numbers with counters (三本 さんぼん, 六杯 ろっぱい, 十分 じゅっぷん, 3本 3ぼん, 四時 よじ,
  一位 いちい, 4月 4がつ, 十四日 じゅうよっか), a small っ only before k, s, t or p (実年齢
  じつねんれい, not MeCab's じっねんれい), and words found wrong on web text: 今 いま except before
  年度, シーズン, 大会… (今話題の), Japanese islands (石垣島 いしがきじま; バリ島 stays とう),
  手 て after a verb (引き取り手), 直に じかに, 生年月日 せいねんがっぴ, 過去問 かこもん, コロナ禍
  ころなか.
- **Corrections learned** from the checked furigana (`src/kanaformer/data/reading_rules.py`,
  494 rules in `reading_rules.json`): a word's reading next to a given content word
  (誕生+日 び, 一+度 いち, 世界+中 じゅう) and voicing after a noun (時計 どけい). Rules from
  weaker contexts (a particle, the word alone) were tried and dropped: learned from Tatoeba
  they turn web text wrong (借金の額 ひたい, 市場 いちば).
- **Result**: 95.9% of checked sentences read exactly as checked, on halves the rules did not
  learn from (`manifests/reading_rules.json`); 98.4% of kanji words.

**The full run** (`manifests/readings.json`, 119 minutes, 26 GB in `<cache>/readings/`):

| | |
|---|---:|
| sentences | 290.9M |
| repeats, left out | 49.3M |
| copied from an exam, left out | 256,695 |
| without a sure reading, left out | 5.2M |
| training targets | 236.1M (7.7 billion characters, 9.6 billion kana) |
| Tatoeba training sentences read | 223,364 of 223,366 |
| Claude sentences read | 24,597 of 24,598 |

Checked over every target: the word lengths always add up to the sentence and its reading. A
kanji word still ends in a small っ before a sound that cannot follow it 17,511 times (0.007%),
most often garbled web text (使っの, 知っを). After the run, 5,261 sentences where 絶 was read ぜっ
(絶滅種, 絶園, 絶不調) were read again with the corrected `readings.py` and replaced in place; the
files are what a new full run would write. Still wrong, and rare: 三羽 (さんば), 絶歌 (ぜっか),
生年月日別.

**Exams, second versions.** The first versions' readings came from unidic-lite alone (私 is
わたくし everywhere). `dev2`, `test2`, `heldout2` and `everyday2` are the same cases with
checked furigana where Tatoeba has them, else Kanaformer's reading; frozen 2026-12-18. The
report leads with them and still shows the first versions.

**Baselines on the second versions.** Mozc gains 0.3–0.7 points on readings as people type
them; the others lose a little: JIME without its model up to 1.2 on dev, karukan 0.5–0.7,
mitsume-medium up to 0.5. The readings that changed are mostly ones MeCab does not give:
なにか for 何か, くじ for 九時, いちにちじゅう for 一日中, きにいって for 気に入って. On dev2 JIME
with rinna's model ties mitsume-medium (93.8) and leads on test2 (94.6); karukan leads on
everyday2 (94.6). Two of dev2's 1,000 readings are mistakes in Tatoeba's own furigana
(ガス[欠|がすけつ], [雨|う]が[降|お]りますか).

**Held-out sites** (`manifests/split.json`): 14,859 documents from 3,483 web sites that are
never trained on, for measuring (`<cache>/split/fineweb2/<file>.heldout.npy`).

**Character set** (`manifests/charset.json`, `text_chars.txt`, `reading_chars.txt`): 3,619
characters (3,297 of them kanji) make up 99.99% of the 7.7 billion characters of training text,
which uses 6,437 in all. 99.7% of web sentences and 99.9% of the checked ones use only those.
The rarest one kept appears 1,756 times. Readings use 176 characters.

## Stage 4: small trials (2026-12-18 to 20)

Built and tested (`tests/test_model.py`):

- **Characters** (`src/kanaformer/vocab.py`, `manifests/vocab.txt`): 3,562 plus 7 special tokens.
  Full-width letters and digits are folded into ordinary ones. Frozen: models depend on it.
- **Examples** (`src/kanaformer/train/data.py`), made from the reading files as training goes:
  60% whole sentences, 40% runs of words cut out of them, half with up to 64 characters of the
  text before. Sentences with a character outside the set are left out. 10% checked sentences.
- **Two designs** (`src/kanaformer/model.py`): an encoder that reads kana and context once with a
  small decoder that writes, and one stack of layers over everything. At 27M parameters the first
  trains 1.6 times faster.
- **Training** (`src/kanaformer/train/run.py`): for a number of hours, not steps; pausing saves,
  and the same command continues at the same batch.
- **Measuring** (`src/kanaformer/train/measure.py`): **web loss**, the average surprise per
  character on the held-out sites (lower is better), and dev2, everyday2 and heldout2. Never
  test2 or AJIMEE before the end of the stage.

**Optimizer: Muon.** After five minutes of training the base model's web loss was 0.21 with Muon
and 3.05 with AdamW (one rate, 1e-3), and with Muon it already converted 71–73% of the first 400
dev2 sentences right.

The trials ran in three rounds, t1 to t3 (`src/kanaformer/train/trials.py`, results in
`results/trials.md`). During round 1 the graphics card was held back to 10 TFLOP/s while
reporting no limit (a full shutdown fixed it), so compare trials only within a round.

**Round 1** (t1, 1.25 hours each):

- Encoder and decoder, not one stack: equal scores on dev2 and everyday2, slightly better on web
  text, and the one stack would be about four times slower when converting, because every
  character written goes through all its layers.
- Encoder 5 + decoder 2 or 4 + 3: no difference worth having. Keep 5 + 2, the faster to convert.
- Checked sentences: from 0 to 10 to 30% of the examples, dev2 goes 89.4, 90.8, 92.5 and
  everyday2 90.3, 92.0, 93.0, while web pieces lose about a point at 30%. But there are few of
  them: at 30%, weeks of training would show each one hundreds of times.
- Four times the size: behind after 1.25 hours, but it had seen 0.8M examples against 3.7M. No
  answer yet, hence round 2.

**Round 2** (t2, 4 hours each) and **round 3** (t3, 1 hour each):

- Size, by web loss after training: 27M 0.059, 112M 0.066, 223M 0.074 after 4 hours; per
  example the larger ones learn more, but they are 4 and 9 times slower. One curve,
  L = 0.010 + 0.0445/N^0.10 + 0.0592/D^0.40 (N parameters and D examples in millions), fits all
  seven finished runs within 1%, and leaving out any one of them hardly moves what it predicts:

  | training | 27M | 112M | 223M |
  |---|---:|---:|---:|
  | 1 day | 0.050 | 0.051 | 0.055 |
  | 1 week | 0.046 | 0.044 | 0.045 |
  | 3 weeks | 0.044 | 0.042 | 0.042 |

  In three weeks the 27M model would see each sentence 13 times, which the curve does not know
  about; 112M sees each 3.6 times, 223M 1.5 times.
- Checked sentences: 30% throughout gives dev2 93.4, everyday2 93.6, against 92.3 and 92.8
  at 10%; none until the last fifth and then half gives 92.8 and 93.3 with a third of the
  repeats. Web pieces: 84.2 to 84.5, the same.
- Twice the learning rate (4e-3): the same scores. Keep 2e-3.

Looked at and left alone: text with ordinary words oddly left in kana (ちりょうやく). Two or more
such words are in 0.09% of the sentences, and most of those are names, children's text or
readings in brackets.

**Chosen for stage 5** (before the milestone exams): encoder-decoder, width 832, encoder 9
layers, decoder 3, 112M parameters, Muon at 2e-3, batches of 12,000 tokens twice. It ties with
223M at three weeks, is ahead if training is cut short, and leaves room on the card. Checked
sentences: a small share throughout and a large one at the end.

**End of stage 4**: the best model, t2-small, scored once on every exam (row
kanaformer-t2-small in results/README.md). Its settings were chosen on dev2 and everyday2,
which the other converters never saw; test2, AJIMEE and Mozc's checks are the fair comparisons.

| | dev2 | everyday2 | test2 | AJIMEE exact | Mozc's checks |
|---|---:|---:|---:|---:|---:|
| kanaformer-t2-small (27M, 4 hours) | 95.0 | 95.7 | 94.2 | 65.0 | 229/311 |
| best of the others | 93.8 | 94.6 | 94.6 (JIME + rinna) | 95.0 (mitsume-medium) | 279/311 |

What it misses on AJIMEE and Mozc's checks are mostly rare and encyclopedic words (突厥, 無謬,
愛新覚羅, 新党さきがけ, 弱冠); AJIMEE comes from Wikipedia. On everyday text the misses are
homophones the sentence does not decide (有線/優先, 根液/今駅) and spellings the exam does not
accept (雨降って for 雨ふって). Two answers to the rare words: weeks of training (stage 5), and
JIME's dictionary, which has them all, when the model goes into JIME (stage 8).

## Stage 5: the teacher (since 2026-12-20)

The 112M design, trained the way t2-large was, for 672 hours (four weeks) on one RTX 4060 Laptop
(`src/kanaformer/train/teacher.py`; `make teacher`, `make progress`, `make pause`):

- checked sentences are 2% of the examples, and 30% in the last 5% of the time;
- web loss and dev2 every 12 hours of training, every exam once at the end;
- it must end before 2027-01-22: if pauses mean the 672 hours no longer fit, `finish_by`
  (2027-01-21 18:00) makes it plan fewer, so the learning rate still comes down in time
  (`run.planned`).

Started 2026-12-20; if it runs without stopping it ends about 2027-01-18. Since 2026-12-22 the
card runs at up to 100 W instead of 55 W, which gives about 19% more examples an hour. The
scores in the middle of the run are not comparable with the trials', which were measured after
their learning rate had come down.

## Stage 8: in JIME (since 2026-12-20, alongside stage 5)

In JIME 0.9.0, with t2-small until the student is ready. `python -m kanaformer.export RUN OUT.bin`
writes the model in 8 bits (27 MB; the same first answer as the trained model on 999 of dev2's
1,000 cases and 627 of everyday2's 628), and JIME's `src/kanaformer.rs` runs it on the CPU (the
same answers as PyTorch on 200 cases, log-probabilities within 0.0001). JIME ranks the best 8
sentences from its dictionary and the model's own by how likely the model finds them plus the
dictionary's cost (more of it for short readings), about 20 ms a conversion.

Two rules took JIME's anchors (306 conversions it must never get wrong) from 293 to 302: the
model reads a particle the way the dictionary spelled it (こんにちは, not こんにちわ), and a
symbol or letter typed by its name (→ for やじるし, Z世代) stays as the dictionary has it.

Every word right, t2-small inside JIME / alone: dev2 95.0 / 95.0, everyday2 95.9 / 95.7, Mozc's
checks 237 / 229. On JIME's held-out Tatoeba test, scored once, 94.0% of sentences have every
word right with the model, against 91.6% without it.

## Next

- Stage 5 runs until about 2027-01-18; then stage 6 (lessons) and 7 (student and 8 bits).
- Left to JIME (stage 8), not the model: offering 3本 next to 三本 for さんぼん.

## Rules

- Never train on an exam; `test`, `test2` and `ajimee` only at milestones ([exams/README.md](exams/README.md)).
- Long jobs must continue from where they stopped (every step so far skips finished files).
- No one's JIME typing history (`~/.local/share/jime/history.json`) is ever used.
- The Mozc converter starts `mozc_server` with a private home folder; started any other
  way, it uses your real Mozc profile.
