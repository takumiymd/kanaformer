"""The model never sees what it is to write, and training examples line up with their text."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kanaformer import vocab  # noqa: E402
from kanaformer.model import PLACES, Config, Kanaformer  # noqa: E402
from kanaformer.paths import home  # noqa: E402
from kanaformer.train import data  # noqa: E402
from kanaformer.train.measure import source  # noqa: E402

SMALL = dict(width=64, heads=4, encoder_layers=2, decoder_layers=2)
PAIRS = [(source("きょうはあめ"), vocab.encode("今日は雨")), (source("にいく", "駅まで"), vocab.encode("に行く")),
         (source("わたしのなまえはなかのです。", "はじめまして。"), vocab.encode("私の名前は中野です。"))]


def model(kind):
    torch.manual_seed(0)
    return Kanaformer(Config(kind=kind, **SMALL)).eval()


def scores(m, pairs):
    """Scores of every character to write, for each pair."""
    if m.config.kind == "encdec":
        src, inp, out = (torch.from_numpy(a) for a in data.collate(pairs))
        h = m.logits(m(src, inp))
        return [h[j][out[j] != 0] for j in range(len(pairs))]
    seq, prefix, out = (torch.from_numpy(a) for a in data.collate_joined(pairs))
    h = m.logits(m(seq, prefix))
    return [h[j][out[j] != 0] for j in range(len(pairs))]


def test_characters():
    assert vocab.decode(vocab.encode("ＡＢＣは１２個")) == "ABCは12個"
    assert len(set(vocab.characters())) == vocab.size()
    assert list(vocab.encode("\n" + vocab.NL_CHAR)) == [vocab.NL, vocab.NL]


@pytest.mark.parametrize("kind", ["encdec", "prefix"])
def test_padding_changes_nothing(kind):
    m = model(kind)
    together = scores(m, PAIRS)
    for pair, got in zip(PAIRS, together):
        alone = scores(m, [pair])[0]
        assert got.shape[0] == len(pair[1]) + 1  # every character and the end
        assert torch.allclose(got, alone, atol=1e-4)


@pytest.mark.parametrize("kind", ["encdec", "prefix"])
def test_sees_all_kana_but_no_later_text(kind):
    m = model(kind)
    src, text = PAIRS[2]
    base = scores(m, [(src, text)])[0]
    other = text.copy()
    other[5] = vocab.encode("犬")[0]
    changed = scores(m, [(src, other)])[0]
    assert torch.allclose(base[:6], changed[:6], atol=1e-5)  # up to and including the one being written
    assert not torch.allclose(base[6:], changed[6:], atol=1e-3)
    last_kana = src.copy()
    last_kana[-2] = vocab.encode("ぬ")[0]
    assert not torch.allclose(base[0], scores(m, [(last_kana, text)])[0][0], atol=1e-4)


@pytest.mark.parametrize("kind", ["encdec", "prefix"])
def test_converting_agrees_with_training(kind):
    """Writing one character at a time picks what the training view scores highest."""
    m = model(kind)
    for (src, _), text in zip(PAIRS, m.convert([s for s, _ in PAIRS], longest=12)):
        written = vocab.encode(text)
        s = scores(m, [(src, written)])[0][:len(written)].clone()
        s[:, :vocab.EOS] = s[:, vocab.EOS + 1:len(vocab.SPECIAL)] = -torch.inf
        assert list(s.argmax(-1).numpy()) == list(written)


def test_pieces_line_up():
    """Pieces are whole words, with the text before them as context."""
    words = [[("駅", "えき"), ("まで", "まで"), ("歩い", "あるい"), ("た", "た"), ("。", "。")],
             [("雨", "あめ"), ("だ", "だ")], None, [("犬", "いぬ"), ("が", "が"), ("いる", "いる")]]
    texts = [w and "".join(a for a, _ in w) for w in words]
    reads = [w and "".join(b for _, b in w) for w in words]
    flat = [x for w in words if w for x in w]
    sizes = [len(w) if w else 0 for w in words]
    group = data.Sentences(texts, reads, np.array([w is not None for w in words]), np.array([0, 0, 0, 0]),
                           np.array([len(a) for a, _ in flat], np.uint8), np.array([len(b) for _, b in flat], np.uint8),
                           np.concatenate([[0], np.cumsum(sizes)]))
    assert list(group.usable) == [0, 1, 3]
    reading_of = dict(flat)
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(300):
        src, tgt = group.examples(group.usable, rng, data.Mix(piece_share=0.7, context_share=0.7, max_context=6))
        for i, s, t in zip(group.usable, src, tgt):
            at = list(s).index(vocab.KANA)
            context, kana, text = vocab.decode(s[1:at]), vocab.decode(s[at + 1:]), vocab.decode(t)
            rest, read = text, ""
            while rest:  # split the text back into the sentence's words
                word = next(w for w in sorted(reading_of, key=len, reverse=True) if rest.startswith(w))
                rest, read = rest[len(word):], read + reading_of[word]
            assert kana == read
            whole = {0: "駅まで歩いた。", 1: "駅まで歩いた。雨だ", 3: "犬がいる"}[i]  # nothing from before a gap
            assert (context + text) in whole
            seen.add((i, context, text))
    assert (0, "駅まで", "歩いた。") in seen and (0, "", "歩いた。") in seen and (1, "いた。", "雨だ") in seen


@pytest.mark.skipif(not (home() / "readings" / "fineweb2").exists(), reason="needs the reading files")
def test_stream_repeats_exactly():
    name, group = data.all_groups()[0]
    part = data.from_group(name, group)
    one = part.examples(part.usable[:500], np.random.default_rng(5), data.Mix())
    two = part.examples(part.usable[:500], np.random.default_rng(5), data.Mix())
    assert all((a == b).all() for x, y in zip(one, two) for a, b in zip(x, y))
    held = data.from_group(name, group, held_out=True)
    assert not set(part.usable) & set(held.usable)


def test_every_trial_can_be_started():
    from kanaformer.train import data, run, trials
    for name, (question, settings) in trials.TRIALS.items():
        s = run.Settings(**settings)
        Config(**s.model)
        data.Mix(**run.mix_of(s, False))
        data.Mix(**run.mix_of(s, True))
        assert question and s.hours > 0, name
    last = run.Settings(**trials.TRIALS["t3-checked-last"][1])
    assert run.mix_of(last, False)["supervised_share"] == 0.0
    assert run.mix_of(last, True)["supervised_share"] == 0.5


def test_a_paused_trial_is_recognised():
    """`make pause` and `make trials` continue a run: its settings come back from config.json."""
    import dataclasses
    import json

    from kanaformer.train import run, trials
    for name, (_, settings) in trials.TRIALS.items():
        saved = json.loads(json.dumps(dataclasses.asdict(run.Settings(**settings))))
        assert run.same_settings(settings, saved), name
        assert not run.same_settings({**settings, "hours": 99}, saved), name


def test_the_teacher_can_be_started():
    from kanaformer.train import data, run, teacher
    s = run.Settings(**teacher.SETTINGS)
    Config(**s.model)
    data.Mix(**run.mix_of(s, False))
    data.Mix(**run.mix_of(s, True))
    assert s.hours == 672 and len(s.measure_at) == 55 and s.measure_at[-1] < 1


def test_a_deadline_shrinks_the_plan():
    import datetime

    from kanaformer.train import run
    s = run.Settings(hours=100, finish_by="2027-01-21T18:00")
    end = datetime.datetime.fromisoformat(s.finish_by).timestamp()
    early = {"seconds": 0.0, "total": None}
    assert run.planned(s, early, end - 1000 * 3600) == 100 * 3600  # plenty of time
    late = {"seconds": 10 * 3600.0, "total": None}
    total = run.planned(s, late, end - run.FINAL_RESERVE - 20 * 3600)
    assert total == 10 * 3600 + 20 * 3600 * run.TRAINING_SHARE
    assert run.planned(s, {"seconds": 10 * 3600.0, "total": total}, end - 1000 * 3600) == total  # never grows
    assert run.planned(s, late, end + 3600) == 10 * 3600  # past it: stop now
    assert run.planned(run.Settings(hours=100), late, end + 3600) == 100 * 3600  # no deadline


def test_kana_places_as_first_counted():
    """read() finds <kana> by position; it must give what the first version, counting, gave."""
    torch.manual_seed(3)
    model = Kanaformer(Config(width=64, heads=2, encoder_layers=1, decoder_layers=1))
    src = torch.randint(len(vocab.SPECIAL), 400, (6, 300))
    for row, where in enumerate([0, 5, 40, 150, 299]):
        src[row, where] = vocab.KANA
    src[2, 200:] = vocab.PAD  # padding after the kana; row 5 has no <kana> at all
    kana = (src == vocab.KANA).cumsum(1)
    place = (kana.cumsum(1) - 1).clamp(0, PLACES - 1)
    first = model.chars(src) + model.kana_place(place) * kana.unsqueeze(-1)
    assert torch.equal(model.read(src), first)
