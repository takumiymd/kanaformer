# Third-party licenses and data sources

kanaformer's code is under the MIT License (see `LICENSE`). Every outside source of text it
learns from or is tested on is listed here, with its licence and the credit it asks for.
Japanese Wikipedia is deliberately not among the training sources, so models trained here
can be released under MIT; see "Not used for training" below.

## Training text

### FineWeb-2 (ODC-By 1.0)

Web text from [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) by
Hugging Face, Japanese subset (`jpn_Jpan`), revision `af9c13333eb9` (the exact row groups are in
`manifests/fineweb2.json`). FineWeb-2 is made available under the
[Open Data Commons Attribution License (ODC-By) v1.0](https://opendatacommons.org/licenses/by/1-0/)
and is subject to [Common Crawl's terms of use](https://commoncrawl.org/terms-of-use). It is
built from Common Crawl snapshots from 2013 to 2024.

Changes: a sample of 8,890 row groups was taken; documents from Wikipedia and its mirrors
were removed; documents were split into sentences, sentences that a person would not type
through an input method were removed, copies of exam sentences were removed, and sentences
are given machine-generated kana readings (MeCab with UniDic). See `src/kanaformer/data/`.

### Tatoeba (CC BY 2.0 FR)

Japanese sentences from [Tatoeba](https://tatoeba.org), export of 2026-12-12, as split by JIME's
`tools/build_eval_corpus.py` (seed 7). Tatoeba sentences are © their authors, who are named in
[TATOEBA_CREDITS.md](TATOEBA_CREDITS.md), and licensed under
[Creative Commons Attribution 2.0 France](https://creativecommons.org/licenses/by/2.0/fr/).
Changes: sentences were filtered, split at sentence ends, and given machine-generated kana
readings (MeCab with UniDic). `exams/dev.tsv`, `exams/test.tsv` and `exams/heldout.tsv` are
Tatoeba sentences; the rest of JIME's split is training text.

Tatoeba's transcriptions (furigana its users checked; export of 2026-12-17, same licence and
authors) are used in stage 3: as the reference for choosing a dictionary, as the source of the
corrections in `src/kanaformer/data/reading_rules.json` (counts of which reading the furigana
give a word in a context; no sentence is copied), and as the readings of the exam sentences
that have them in `exams/dev2.tsv`, `test2.tsv` and `heldout2.tsv`.

### Sentences written by Claude

`exams/everyday.tsv` (written by claude-sonnet-5-5, testing only) and the contrast sentences
in JIME's `training/claude_sentences.tsv` (written by claude-haiku-5-5 with JIME's
`tools/claude_sentences.py`, used for training) were generated with Anthropic's Claude for this project. Their use is governed
by Anthropic's terms.

## Exams

### Mozc's regression checks (BSD 3-Clause)

`exams/mozc.tsv` holds the top-1 conversion checks from Mozc's
`src/data/test/quality_regression_test/oss.tsv` at commit `5e1d00b088100cc26b9538df061193c7b4bb9859`.
The text below is reproduced verbatim from Mozc's `LICENSE` file:

```text
Copyright 2010-2018, Google Inc.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

  * Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.
  * Redistributions in binary form must reproduce the above
    copyright notice, this list of conditions and the following disclaimer
    in the documentation and/or other materials provided with the
    distribution.
  * Neither the name of Google Inc. nor the names of its
    contributors may be used to endorse or promote products derived from
    this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### AJIMEE-Bench (CC BY-SA 3.0, not stored here)

[AJIMEE-Bench](https://github.com/azooKey/AJIMEE-Bench) `JWTD_v2/v1` at commit
`401666cd56d1a570c2021798b64b6da4396bfd45` is built from the Japanese Wikipedia Typo Dataset
(Kyoto University) and licensed under CC BY-SA 3.0. It is used only to test, is downloaded into
the cache folder by `kanaformer exams`, and is not part of this repository. Its sentences are
removed from all training text.

## Not used for training

- Japanese Wikipedia (CC BY-SA): left out by choice, including copies on wikiwand and Weblio.

## Tools

- [MeCab](https://taku910.github.io/mecab/) through [fugashi](https://github.com/polm/fugashi)
  (MIT), with [unidic-lite](https://github.com/polm/unidic-lite) (UniDic 2.1.2, BSD 3-Clause),
  for word splitting and kana readings.
- [UniDic](https://clrd.ninjal.ac.jp/unidic/) cwj 2023.02 (NINJAL; BSD 3-Clause, LGPL 2.1 or
  GPL 2.0, our choice BSD) for the kana readings of the training text from stage 3, and UniDic
  3.1.0 for one comparison. Used as tools; not redistributed.

## Converters measured against (not redistributed)

These are downloaded and built in the cache folder only to measure them; none of their code
or models is part of kanaformer.

| converter | source | licence |
|---|---|---|
| Mozc | the installed fcitx5-mozc package | BSD 3-Clause |
| mitsume-v1 | sizumita/mitsume-engine, sizumita/mitsume-v1-* models | Apache-2.0 |
| karukan | togatoga/karukan, togatogah/jinen-v2-small.gguf | MIT OR Apache-2.0; model CC BY-SA 4.0 |
| Zenzai | azooKey/AzooKeyKanaKanjiConverter, Miwa-Keita/zenz-v3.2-small-gguf, fkunn1326/llama.cpp | MIT; model CC BY-SA 4.0 |
| JIME | takumiymd/jime | MIT (data BSD 3-Clause, NAIST-2003, CC BY 2.0) |
