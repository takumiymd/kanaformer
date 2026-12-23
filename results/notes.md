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
