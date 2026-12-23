# Exams

The test sets kanaformer and every other converter are measured on. They were fixed on
2026-12-17, before any training, and `exams/SHA256SUMS` holds their checksums: every
`kanaformer` command checks them and refuses to run if a file changed.

Rules:

1. Never train on an exam. The data pipeline removes from all training text every copy of
   an exam text and every sentence containing a whole exam sentence; a sentence that only
   shares a phrase with an exam goes too, unless the phrase is common on the web
   (ありがとうございます). The rule, and the list of those common phrases, are in
   `src/kanaformer/data/clean.py` and `manifests/clean.json`.
2. `test`, `test2` and `ajimee` are milestone exams. Score them for the baselines and at the
   end of a stage, never to choose between settings, or they stop measuring anything.
3. Exams are not edited, even to fix a wrong answer. A corrected exam is a new file with a
   new name, and both are reported until the old one is retired.

| file | cases | from | what it tests |
|---|---:|---|---|
| `dev.tsv` | 1,000 | JIME `eval/tatoeba_dev.tsv` | short everyday sentences (Tatoeba); JIME's settings were tuned on these |
| `test.tsv` | 1,000 | JIME `eval/tatoeba_test.tsv` | the same kind of sentences, kept for milestones |
| `heldout.tsv` | 6,000 | last 6,000 lines of JIME's Tatoeba training split | the same kind again, held out of kanaformer's training. Not a fair test of JIME: JIME's shipped corrections were trained on them |
| `everyday.tsv` | 628 | JIME `eval/everyday_test.tsv` | chat and work messages written by claude-sonnet-5-5 for testing only; some readings are imperfect (四日 read よんか) |
| `dev2.tsv`, `test2.tsv`, `heldout2.tsv`, `everyday2.tsv` | as above | the four above | the same cases with readings as people type them (see below) |
| `mozc.tsv` | 311 | Mozc `oss.tsv` at commit 5e1d00b | Mozc's own top-1 regression checks: an exact answer, or a regular expression that must (not) match. One case changed from the copy JIME used before 2026-12-17 (Mozc fixed 優先→有線) |
| AJIMEE-Bench | 200 | azooKey/AJIMEE-Bench `JWTD_v2/v1` at commit 401666c | fragments of Wikipedia sentences, half with the text before the cursor; several accepted answers. The benchmark other neural converters publish. CC BY-SA 3.0, so it is downloaded into the cache folder instead of being stored here |
| `anchors.tsv` | 306 | JIME `eval/anchors.tsv` | conversions JIME must never get wrong, some typed in romaji; for JIME only |

Formats: `dev`, `test`, `heldout`, `everyday` and `anchors` are `reading<TAB>expected`, the
format of JIME's `jime eval`. `mozc.tsv` is `label<TAB>key<TAB>value<TAB>command`.

## Second versions (2026-12-18)

The readings of `dev`, `test`, `heldout` and `everyday` were made by MeCab with unidic-lite
and nothing else, and many are not what people usually type: every 私 is わたくし (136 sentences of
dev), 何を is なんを, 日本 is にっぽん, 五分 is ごぷん, 一度 is いっど. A converter is then asked
to convert input it rarely gets. Measured against the furigana Tatoeba's users checked by
hand, MeCab with unidic-lite and no corrections reads 81% of sentences right
(`manifests/reading_check.json`).

`dev2.tsv`, `test2.tsv`, `heldout2.tsv` and `everyday2.tsv` keep every case and every answer
and change only the readings (`src/kanaformer/data/exam_readings.py`):

- a Tatoeba sentence whose furigana a Tatoeba user checked gets that reading (452 of dev,
  423 of test, 2,525 of heldout, 1 of everyday);
- every other sentence gets kanaformer's own reading, the one its training text is read with
  (stage 3: UniDic 2023.02 with the corrections in `readings.py` and `reading_rules.json`).
  On checked sentences it did not learn from, that reading is the checked one for 95.8% of
  sentences (`manifests/reading_rules.json`). The exams were built on 2026-12-18 before the
  last fixes to those rules. With the final rules 10 of the 5,227 machine readings would
  differ: 8 for the better (今 こん in 今出発しなさい, 今金欠で and 今駅に着いたよ; 過去問
  かこといを, 何杯 なんはい, 行き方 ゆきがた, 十四日 じゅうよにち, 一位 いっい), one for the worse
  (全て込み すべてこみ would become ごみ), and one wrong both ways (三羽 みっわ, which is さんば).
  That is 0.2% of the machine readings, too few for third versions.

About a fifth of the readings changed (210 of dev, 217 of test, 1,214 of heldout, 52 of
everyday; `manifests/exam_readings.json` lists examples).

Neither source is perfect. Where the checked furigana and kanaformer's reading disagree
(19 of the 452 checked dev sentences, 99 of the 2,525 in heldout), a sample of 26 showed the
furigana right three times in four (行った いった, not おこなった; 風 かぜ, not ふう) and wrong
about one time in five (自転車 じでんしゃ, 同じ どうじ, 二人 ににん). So roughly 1% of the
checked readings are wrong, and somewhat more of kanaformer's own (it gets 95.9% of checked
sentences right). Keeping only furigana that MeCab can produce on one of its 50 best
analyses was tried: it removes some typos (ガス欠 がすがすけつ) but also right furigana
(従妹 いとこ), about 4 sentences better in 3,000, so it was not used. The rules were never learned from
exam sentences. The second versions were built and checked once, then frozen; the first
versions stay frozen too, and `kanaformer report` shows both. The second versions are the
ones to read: the first are kept so earlier numbers can still be compared.

## Scoring

`kanaformer baseline NAME` writes every answer to `<cache>/results/NAME/<exam>.tsv` and the
scores to `results/NAME.json`; `kanaformer report` collects them in `results/README.md`.

- **every word right** (the main number): the answer is the expected text, or the same
  words spelled differently (子供 for 子ども, 分かる for わかる). Words are compared by UniDic's dictionary
  form with MeCab, exactly as JIME's `tools/score_eval.py` does, so JIME's earlier numbers
  carry over (checked: JIME's November build scores 91.2% on dev and 83.1% on everyday here,
  as in JIME's own evaluation).
- **exact**: character for character one of the accepted answers. For AJIMEE this is the
  benchmark's own Acc@1, the number other converters publish.
- **mozc**: how many of Mozc's 311 checks pass.
