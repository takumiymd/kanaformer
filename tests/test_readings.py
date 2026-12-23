"""Readings as people type them (stage 3). Needs UniDic 2023.02 in the cache: make download."""

import pytest

from kanaformer.data import reading_rules
from kanaformer.data.read import DICTIONARY
from kanaformer.data.readings import Reader, aligned, from_furigana, furigana_units
from kanaformer.paths import cache

DICDIR = cache("tools", DICTIONARY)
needs_dictionary = pytest.mark.skipif(not (DICDIR / "sys.dic").exists(), reason="UniDic 2023.02 not downloaded")


@pytest.fixture(scope="module")
def reader():
    return Reader(str(DICDIR), reading_rules.load())


@needs_dictionary
@pytest.mark.parametrize("text, reading", [
    # forms people type, not the ones UniDic prefers
    ("私は本当にうれしい", "わたしはほんとうにうれしい"),
    ("何を食べたい？", "なにをたべたい？"),
    ("明日は日本に行く", "あしたはにほんにいく"),
    # a voiced form needs something to join (隅田川, 寝不足), not a particle or a time word
    ("頭から川に落ちた", "あたまからかわにおちた"),
    ("隅田川の花火", "すみだがわのはなび"),
    ("燃料が不足していた", "ねんりょうがふそくしていた"),
    ("寝不足だ", "ねぶそくだ"),
    ("昨日時計を買った", "きのうとけいをかった"),
    ("簡易版", "かんいばん"),
    # learned from checked furigana
    ("誕生日おめでとう", "たんじょうびおめでとう"),
    ("世界中の人", "せかいじゅうのひと"),
    ("腕時計を買った", "うでどけいをかった"),
    ("予想通りだった", "よそうどおりだった"),
    ("一日中家にいた", "いちにちじゅういえにいた"),
    ("四月一日に", "しがつついたちに"),
    ("最悪の一日だった", "さいあくのいちにちだった"),
    ("一度だけ", "いちどだけ"),
    # numbers and counters
    ("五分で着く", "ごふんでつく"),
    ("十分くらい遅れる", "じゅっぷんくらいおくれる"),
    ("それで十分だ", "それでじゅうぶんだ"),
    ("三本と六杯と八匹", "さんぼんとろっぱいとはっぴき"),
    ("三階まで何階ある？", "さんかいまでなんかいある？"),
    ("十四時に四月から", "じゅうよじにしがつから"),
    ("3本で10分", "3ぼんで10ぷん"),
    ("七時と九時", "しちじとくじ"),
    ("一位になった", "いちいになった"),
    ("ご飯が何杯でも進む", "ごはんがなんばいでもすすむ"),
    ("過去問と一番安い行き方", "かこもんといちばんやすいいきかた"),
    ("2023年4月からコロナ禍で", "2023ねん4がつからころなかで"),
    ("クリーム色の通常版", "くりーむいろのつうじょうばん"),
    ("十四日に一目惚れした", "じゅうよっかにひとめぼれした"),
    ("実年齢と生年月日", "じつねんれいとせいねんがっぴ"),
    ("直に話した立役者", "じかにはなしたたてやくしゃ"),
    ("絶滅種の話は絶対にしない", "ぜつめつしゅのはなしはぜったいにしない"),
    ("体調が絶不調だ", "たいちょうがぜつふちょうだ"),
    ("絶っ対に行く", "ぜっったいにいく"),
    ("登録年月を確かめる", "とうろくねんがつをたしかめる"),
    ("絶対手に入れたい", "ぜったいてにいれたい"),
    ("生活エンタ知っ得", "せいかつえんたしっとく"),
    ("絶対手に入れたい知っ得情報", "ぜったいてにいれたいしっとくじょうほう"),
    ("真っ新になった", "まっさらになった"),
    ("今話題の店で今年度と今シーズン", "いまわだいのみせでこんねんどとこんしーずん"),
    ("今一度、今大会を振り返る", "いまいちど、こんたいかいをふりかえる"),
    ("石垣島とバリ島と無人島", "いしがきじまとばりとうとむじんとう"),
    ("運転手さんが引き取り手を探す", "うんてんしゅさんがひきとりてをさがす"),
    ("富士見ヶ丘で三ヶ月", "ふじみがおかでさんかげつ"),
])
def test_reading(reader, text, reading):
    assert reader.reading(text) == reading


@needs_dictionary
def test_word_lengths_add_up(reader):
    text = "トムは駅まで歩いて三十分かかると言った。"
    words = reader.words(text)
    assert "".join(s for s, _, _ in words) == text
    assert "".join(r for _, r, _ in words) == "とむはえきまであるいてさんじゅっぷんかかるといった。"


def test_furigana_units_and_alignment():
    marked = "[日曜日|にち|よう|び]に[今日|きょう]、[三|さん]ヶ[月|げつ]"
    assert from_furigana(marked) == ("日曜日に今日、三ヶ月", "にちようびにきょう、さんかげつ")
    units = furigana_units(marked)
    words = [("日曜", "", ""), ("日", "", ""), ("に", "", ""), ("今", "", ""), ("日", "", ""), ("、", "", "")]
    assert aligned(words, units[:7]) == ["にちよう", "び", "に", None, None, "、"]
    # ヶ outside the brackets is read by the furigana after it (三ヶ[月|かげつ]) or as か
    assert from_furigana("[三|さん]ヶ[月|かげつ]")[1] == "さんかげつ"


def test_learned_rules_only_use_trusted_contexts():
    rules = reading_rules.load().table
    assert rules, "reading_rules.json is empty"
    for (kind, surf, reading, ctx), (best, share) in rules.items():
        assert kind in ("prev", "next", "kind")
        assert share >= 0.6
        if kind == "kind":
            assert ctx == "N" and (best == reading or reading_rules.voicing_only(reading, best))
        else:
            assert reading_rules.CONTENT.search(ctx)
