# Baselines

Written by `kanaformer report`; every number comes from `kanaformer baseline NAME`, and
every answer is kept in the cache folder (`results/NAME/EXAM.tsv`).

Percent of sentences with every word right (spelling variants allowed), the number of
Mozc's checks passed, and AJIMEE-Bench's own exact-match Acc@1 with every word right in
brackets. dev, everyday, heldout and test are the second versions (dev2 and so on), with
readings as people type them; the first versions are in the table after. The exams are
described in [exams/README.md](../exams/README.md).

| converter | dev | everyday | heldout | test | Mozc's checks | AJIMEE exact (every word right) | reads context |
|---|---:|---:|---:|---:|---:|---:|---|
| mitsume-medium | 93.8 | 92.0 | 93.4 | 93.1 | 279/311 | 95.0 (96.5) | yes |
| mitsume-xsmall | 92.2 | 89.8 | 92.1 | 91.9 | 267/311 | 89.0 (90.5) | yes |
| zenzai-small | 93.3 | 91.1 | 92.1 | 93.6 | 253/311 | 85.5 (86.0) | yes |
| karukan-small | 92.8 | 94.6 | 92.7 | 93.8 | 269/311 | 80.5 (89.0) | yes |
| kanaformer-t2-small | 95.0 | 95.7 | 94.3 | 94.2 | 229/311 | 65.0 (68.0) | yes |
| mozc | 82.1 | 79.5 | 81.8 | 82.8 | 240/311 | 51.0 (53.0) | no |
| jime-dec17-rinna | 93.8 | 92.4 | 96.3 | 94.6 | 242/311 | 46.0 (52.5) | no |
| jime-branch-rinna | 93.7 | 92.5 | 96.3 | 94.6 | 242/311 | 36.0 (41.0) | no |
| jime-dec17 | 91.2 | 86.1 | 95.9 | 91.0 | 214/311 | 32.0 (36.0) | no |
| jime-branch | 91.2 | 86.1 | 95.9 | 90.9 | 214/311 | 23.5 (27.0) | no |
| jime-nov16 | 89.9 | 83.6 | 95.7 | 90.3 | 210/311 | 19.5 (24.0) | no |

The first versions, whose readings came from MeCab alone (私 read わたくし and so on):

| converter | dev | everyday | heldout | test |
|---|---:|---:|---:|---:|
| mitsume-medium | 94.0 | 92.5 | 93.8 | 93.2 |
| mitsume-xsmall | 92.2 | 89.8 | 92.4 | 92.1 |
| zenzai-small | 93.4 | 91.2 | 92.2 | 92.8 |
| karukan-small | 93.5 | 95.1 | 93.3 | 94.5 |
| kanaformer-t2-small | 94.2 | 95.1 | 93.7 | 92.9 |
| mozc | 81.5 | 78.8 | 81.5 | 82.1 |
| jime-dec17-rinna | 94.5 | 92.4 | 96.9 | 94.7 |
| jime-branch-rinna | 94.4 | 92.5 | 96.9 | 94.7 |
| jime-dec17 | 92.4 | 85.7 | 96.8 | 91.6 |
| jime-branch | 92.4 | 85.8 | 96.7 | 91.5 |
| jime-nov16 | 91.2 | 83.1 | 96.7 | 90.6 |

| converter | what was measured | settings |
|---|---|---|
| mitsume-medium | mitsume-v1-medium, 252.5M parameters, engine 2eb50237 | CPU, q8_0 CharLM (mitsume-ggml-eval defaults), 5 candidates |
| mitsume-xsmall | mitsume-v1-xsmall, 27.6M parameters, engine 2eb50237 | CPU, q8_0 CharLM (mitsume-ggml-eval defaults), 5 candidates |
| zenzai-small | zenz-v3.2-small (Q5_K_M), 95.1M parameters, engine 6da81743 | anco evaluate defaults: config_n_best 10, unlimited Zenzai inference, left context |
| karukan-small | jinen-v2-small (Q8_0), 109.5M parameters, engine 9e98d966 | karukan ajimee-bench: greedy generation, left context on, n_ctx 512 |
| kanaformer-t2-small | kanaformer t2-small, 26.6M parameters, 4 hours of training (stage 4) | graphics card, bf16, greedy; left context, at most 64 characters |
| mozc | fcitx5-mozc 3.35.6354.2-1 | default config, incognito, no history learning; romaji typing, Space, Enter |
| jime-dec17-rinna | JIME development build, later on 2026-12-17 (readings may start with a particle) + the fine-tuned rinna model | jime eval --tsv: no user history, first candidate |
| jime-branch-rinna | JIME development build of 2026-12-17 (before 0.9.0) + a fine-tuned rinna japanese-gpt2-xsmall | jime eval --tsv: no user history, first candidate |
| jime-dec17 | JIME development build, later on 2026-12-17 (readings may start with a particle), no language model | jime eval --tsv: no user history, first candidate |
| jime-branch | JIME development build of 2026-12-17 (before 0.9.0), no language model | jime eval --tsv: no user history, first candidate |
| jime-nov16 | JIME as built on 2026-11-16, no language model | jime eval --tsv: no user history, first candidate |

## Notes

- Each converter runs its published model through its own evaluation tool where it has one
  (mitsume's evaluator, karukan's `ajimee-bench`, azooKey's `anco evaluate`), with that tool's
  default settings. Each was built for its own inputs and uses, so these numbers say how it
  does on these exams, not how good it is at what it was made for. If one is run wrongly,
  please open an issue.
- Measured on 2026-12-17 on one laptop, CPU only, often while other jobs ran, so no speeds
  are given here. Speed is measured on an idle machine at the end (stage 9).
- Every converter gets the whole reading at once, and its first answer counts: typing a
  phrase and pressing Space once. Converters that read context also get the text before the
  cursor, on the 100 AJIMEE cases that have it.
- `heldout` is not a fair test of JIME: JIME's shipped corrections were trained on those
  sentences. Mozc's checks were written against Mozc's own answers, which may favour it,
  and JIME was tuned while measured on them.
- karukan writes `?` and `!` half-width where the exams have full width (89 of the 1,000 dev
  sentences). That lowers its exact rate, not every word right.
- mitsume-v1-medium publishes 95.5% on AJIMEE; it scores 95.0% here with its own default
  settings, one case fewer.
- AJIMEE cases are pieces cut out of Wikipedia sentences, and 76 of them begin with a
  particle (の, に, は, を…). JIME converts every reading as if it started a sentence, and
  turns that particle into a word (の → 野, に → 二) in 48 of the 76 with its language model,
  Mozc in 8, the neural converters in none. That, and long sentences full of names, is most
  of JIME's gap on AJIMEE. jime-dec17 is the fix (a reading may start with a particle):
  AJIMEE exact 23.5 → 32.0 without the model, 36.0 → 46.0 with it.
- The second versions (dev2 and so on) have readings as people type them. Mozc gains 0.3–0.7
  points on them; the others lose up to 1.2. The readings that changed are mostly ones MeCab
  does not give: なにか for 何か, くじ for 九時, いちにちじゅう for 一日中, きにいって for 気に入って. Two of dev2's 1,000 readings are mistakes in Tatoeba's own
  furigana (ガス欠 がすがすけつ, 今日雨が降りますか きょううがおりますか); see exams/README.md.
- kanaformer-t2-small is the best model of stage 4 (27M parameters, 4 hours of training, a
  tenth of the sentences seen once), measured once on every exam on 2026-12-20, on the
  graphics card. Its settings were chosen on dev2, everyday2, heldout2 and held-out web text,
  which the other converters never saw, so those three columns flatter it; test2, Mozc's
  checks and AJIMEE are the fair comparisons. Most of what it gets wrong on AJIMEE and Mozc's checks are
  rare and encyclopedic words (突厥, 無謬, 愛新覚羅, 棟方志功, 弱冠): AJIMEE's sentences come
  from Wikipedia, which kanaformer does not train on, and a short training has not met them.
