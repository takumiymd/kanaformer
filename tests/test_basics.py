"""Quick checks of the pieces every result depends on. Run: python -m pytest tests"""

from kanaformer import exams, score
from kanaformer.converters import mozc
from kanaformer.data import clean


def test_exams_are_frozen_and_complete():
    exams.verify()
    sizes = {name: len(exams.load(name)) for name in exams.ALL}
    assert sizes == {"dev": 1000, "everyday": 628, "mozc": 311, "heldout": 6000, "test": 1000,
                     "ajimee": 200, "anchors": 306, "dev2": 1000, "everyday2": 628, "heldout2": 6000,
                     "test2": 1000}
    for first, second in exams.SECOND_VERSIONS.items():
        assert [c.answers for c in exams.load(first)] == [c.answers for c in exams.load(second)]


def test_ajimee_is_read_as_hiragana_with_context():
    cases = exams.load("ajimee")
    assert all("ァ" > c or c > "ヶ" for case in cases for c in case.reading)
    assert sum(bool(case.context) for case in cases) == 100


def test_scoring_tells_variants_from_errors():
    case = exams.Case("dev", "1", "こどもがわかる", ["子どもがわかる"])
    assert score.judge(case, "子どもがわかる") == "exact"
    assert score.judge(case, "子供が分かる") == "variant"
    assert score.judge(case, "子供が和歌る") == "wrong"
    assert score.judge(case, None) == "wrong"
    # A limit it shares with JIME's scorer: MeCab reads 何時頃 as one word, so it is not
    # matched with 何時ごろ (three words) and counts as wrong.
    late = exams.Case("dev", "2", "なんじごろ", ["何時ごろ"])
    assert score.judge(late, "何時頃") == "wrong"


def test_mozc_checks():
    match = exams.Case("mozc", "1", "これはうれしいごさんです", [".*誤算.*"], check="match")
    assert score.judge(match, "これは嬉しい誤算です") == "pass"
    notmatch = exams.Case("mozc", "2", "これはだめだというし", [".*シ"], check="notmatch")
    assert score.judge(notmatch, "これはダメだという詩") == "pass"
    assert score.judge(notmatch, "これはダメだというシ") == "fail"


def test_mozc_romaji_covers_exam_readings():
    missing = [c.reading for name in ("dev", "test", "everyday", "heldout", "ajimee")
               for c in exams.load(name) if mozc.keys_for(c.reading) is None]
    assert len(missing) == 0, missing[:5]
    assert mozc.keys_for("きゃっぷ、ん。") == "kilyaltupu,nn."


def test_exam_check_catches_copies_but_not_phrases():
    check = clean.ExamCheck()
    assert check.match("今週末ひま？久しぶりにごはん行こうよ") >= 0
    assert check.match("昨日は今週末ひま？久しぶりにごはん行こうよと言われた") >= 0
    assert check.match("まったく関係のない文です。") == -1
    assert check.match("よろしくお願いいたします。") == -1


def test_typable_sentences():
    assert clean.is_typable("今日はいい天気ですね。")
    assert not clean.is_typable("★☆★大特価★☆★")
    assert not clean.is_typable("あ")
    assert not clean.is_typable("東京都港区六本木一丁目二番地三号室四階五号館")
    assert clean.tidy(" ｶﾀｶﾅです ") == "カタカナです"


def test_exam_copies_always_go_but_shared_phrases_can_stay():
    import numpy as np
    check = clean.ExamCheck()
    stock = np.ones(len(check.texts), dtype=bool)  # as if every exam text were a stock phrase
    rare = np.zeros(len(check.texts), dtype=bool)
    exam = "ご不明な点がございましたらお気軽にお申し付けください。"  # exams/everyday.tsv
    assert clean.exam_verdict(check.hits(exam), stock) == "copy"
    assert clean.exam_verdict(check.hits("また、" + exam), stock) == "copy"
    # shares 20 characters with it, but is a different sentence
    other = "また、ご不明な点がございましたらお気軽にお申し出ください。"
    assert clean.exam_verdict(check.hits(other), stock) is None
    assert clean.exam_verdict(check.hits(other), rare) == "rare"
    # a short exam phrase used inside a longer sentence
    assert clean.exam_verdict(check.hits("本当にありがとうございます。"), stock) is None
    assert clean.exam_verdict(check.hits("まったく関係のない文です。"), rare) is None
