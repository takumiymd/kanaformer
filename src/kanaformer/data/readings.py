"""Stage 3: kana readings, as a person types them, for every training sentence.

A reading is what the user types before converting: hiragana for Japanese words (the
orthographic kana, so the particle は stays は and 東京 is とうきょう, as typed, not as
pronounced), with digits, Latin letters and punctuation as they are typed. Readings come
from MeCab with a UniDic dictionary. A sentence gets no reading when any word has none, or
when MeCab reads a kana word differently from how it is written (a sign the analysis went
wrong); such sentences can still serve as the text before the cursor, never as a target.

Every reading is kept with its word boundaries, so later stages can cut a sentence into
the pieces people convert mid-sentence (駅まで [commit] にいく).
"""

import re
import unicodedata

import fugashi

PUNCT = set("、。，．・：；？！゛゜´｀¨＾￣＿ヽヾゝゞ〃仝々〆〇ー―‐／＼～∥｜…‥‘’“”（）〔〕［］｛｝〈〉《》「」『』【】"
            "＋－±×÷＝≠＜＞≦≧∞∴♂♀°′″℃￥＄￠￡％＃＆＊＠§☆★○●◎◇◆□■△▲▽▼※〒→←↑↓〓"
            "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ 　〜")
ALNUM = re.compile(r"^[0-9A-Za-z０-９Ａ-Ｚａ-ｚ]+$")
KATAKANA = re.compile(r"^[ァ-ヺー]+$")
HIRAGANA = re.compile(r"^[ぁ-ゖー]+$")
KANA = re.compile(r"^[ぁ-ゖァ-ヺー]+$")
KANJI = re.compile(r"[一-鿿々〆ヶ]")
# What a reading may hold: hiragana and ー, ASCII, and punctuation typed directly.
TYPABLE = re.compile(r"^[ぁ-ゖゔー0-9A-Za-z、。，．・！？「」『』（）〜…!-/:-@\[-`{-~ ]+$")
# UniDic splits some compounds and reads the second part on its own, losing the voicing a
# typist uses: 日曜日 is 日曜 + 日 (ヒ), typed にちようび. (As in JIME's tools.)
VOICED_AFTER = {("曜", "日"): "び"}
# Words UniDic reads in a form people rarely type (measured on Tatoeba's checked furigana,
# see reading_check.py): 私 is わたし far more often than わたくし.
TYPED_FORM = {("私", "わたくし"): "わたし", ("日本", "にっぽん"): "にほん", ("明日", "あす"): "あした",
              ("一晩", "いちばん"): "ひとばん", ("本当", "ほんと"): "ほんとう", ("鶏肉", "けいにく"): "とりにく",
              ("明後日", "みょうごにち"): "あさって", ("行き方", "ゆきがた"): "いきかた"}
# UniDic keeps a voiced form of many words for compounds (川 ガワ in 隅田川, 不足 ブソク in
# 寝不足) and MeCab sometimes picks it for the word on its own (頭から川に). The voiced form
# needs something before it to join: a noun, prefix or suffix, or a verb stem.
# (A noun that can work as an adverb joins too: 通常版, 一目惚れ, 普段どおり. MeCab picks the
# voiced form after one almost only in compounds; そのまま川へ is a rare exception.)
UNVOICE = dict(zip("がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ", "かきくけこさしすせそたちつてとはひふへほはひふへほ"))
JOINS = {"名詞", "接頭辞", "接尾辞", "形状詞"}  # 形状詞 for 簡易版 かんいばん
AFTER_ADVERBS = {"気味"}  # ぽっちゃり気味 ぽっちゃりぎみ
# Before these particles 何 is なに (何を, 何が, 何も, 何か) and 他 is ほか (他の, 他に).
NANI_BEFORE = {"を", "が", "も", "か", "に", "より", "へ"}
HOKA_BEFORE = {"の", "に", "は", "を", "が", "も", "で", "と"}


# Parts of speech, one letter each (UniDic's pos1; numerals and proper nouns get their own).
POS_CLASS = {"名詞": "N", "副詞可能": "N", "数詞": "#", "固有名詞": "Q", "代名詞": "R", "動詞": "V", "形容詞": "A", "形状詞": "M",
             "副詞": "D", "連体詞": "T", "接続詞": "C", "感動詞": "I", "助詞": "P", "助動詞": "X",
             "接頭辞": "F", "接尾辞": "S", "補助記号": "Y", "記号": "Y", "空白": "Y"}


def kata_to_hira(s: str) -> str:
    # ヶ and ヵ (as in 三ヶ月) are typed か; the small hiragana ゖ and ゕ never are.
    return "".join("か" if c in "ヶヵ" else chr(ord(c) - 0x60) if "ァ" <= c <= "ヺ" and c not in "ヷヸヹヺ"
                   else c for c in s)


class Reader:
    """Readings from MeCab with one UniDic dictionary (a folder with sys.dic and dicrc)."""

    def __init__(self, dicdir: str, rules=None, corrected=True):
        """rules: corrections learned from checked furigana (reading_rules.load()), or None.
        corrected=False reads as MeCab does, without the corrections written here."""
        self.dicdir = dicdir
        self.rules = rules
        self.corrected = corrected
        self.tagger = fugashi.GenericTagger(f'-d "{dicdir}" -r /dev/null')
        fields = len(next(iter(self.tagger("東京"))).feature)
        # The orthographic kana (仮名形出現形): field 17 of UniDic 2.x's 26, 20 of 3.x's 29.
        self.kana = {26: 17, 29: 20}[fields]

    def words(self, text: str):
        """[(surface, reading, pos1)] for the sentence, or None if it has no sure reading."""
        out, whole, prev, prev_pos, joins = [], [], "", "", False
        for w in self.tagger(text):
            surf = w.surface
            f = w.feature
            pos = f[1] if f[1] in ("数詞", "固有名詞") else f[2] if f[2] == "副詞可能" else f[0]
            if all(c in PUNCT for c in surf):
                reading = surf
            elif ALNUM.match(surf):
                reading = unicodedata.normalize("NFKC", surf)
            elif surf in ("ヶ", "ヵ"):
                kana = f[self.kana] if len(f) > self.kana else "*"
                reading = kata_to_hira(kana) if kana in ("カ", "ガ") else "か"  # 富士見ヶ丘 が, 三ヶ月 か
            elif KANA.match(surf):
                # Kana is typed as written, known word or not (やーつ, イキイキ). A hiragana
                # word MeCab reads otherwise means the analysis went wrong.
                reading = kata_to_hira(surf)
                kana = f[self.kana] if len(f) > self.kana else "*"
                if HIRAGANA.match(surf) and kana not in ("", "*") and kata_to_hira(kana) != surf:
                    return None
            else:
                kana = f[self.kana] if len(f) > self.kana else "*"
                if not kana or kana == "*":
                    return None
                reading = kata_to_hira(kana)
                whole.append(whole_form(surf, reading, f))
                if not self.corrected:
                    pass
                elif (prev[-1:], surf) in VOICED_AFTER:
                    reading = VOICED_AFTER[(prev[-1:], surf)]
                elif f[14] in ("濁音形", "半濁音形") and not joins \
                        and not (surf in AFTER_ADVERBS and prev_pos == "副詞"):
                    reading = UNVOICE.get(reading[0], reading[0]) + reading[1:]
            out.append((surf, reading, pos))
            if len(whole) < len(out):
                whole.append(None)
            prev, prev_pos = surf, f[0]
            joins = f[0] in JOINS or (f[0] == "動詞" and f[5].startswith("連用形"))
        if not out:
            return None
        if self.corrected:
            out = numbers(typed_forms(out))
        before = out
        if self.rules is not None:
            out = self.rules.apply(out)
        if self.corrected:
            out = no_small_tsu_before_vowels(out, before, whole)
        if not TYPABLE.match("".join(r for _, r, _ in out)):
            return None
        return out

    def reading(self, text: str):
        words = self.words(text)
        return None if words is None else "".join(r for _, r, _ in words)


# Counters whose reading follows the number before them. 一, 六, 八, 十 and 百 end in a
# small っ before some rows (いっかい, ろっぽん, はっさつ, じゅっこ, ひゃっかい); after っ a
# counter of the は row starts with p (いっぽん). After ん (三, 千, 万, 何) some voice (さんぼん,
# さんぞく) and some take p (さんぷん, さんぱつ); 四 (よん) voices none of them, and takes p
# only in 四分 よんぷん. (三階 is さんかい in Tatoeba's checked furigana, every time.)
COUNTERS = {
    "分": "p", "本": "b", "杯": "b", "匹": "b", "発": "p", "泊": "p", "歩": "p", "敗": "p", "票": "p",
    "品": "p", "遍": "b", "回": "", "個": "", "階": "", "軒": "b", "件": "", "ヶ所": "", "か所": "",
    "箇所": "", "カ所": "", "ヶ月": "", "か月": "", "カ月": "", "ヵ月": "", "曲": "", "巻": "", "缶": "",
    "機": "", "期": "", "区": "", "校": "", "冊": "", "足": "b", "歳": "", "才": "", "週": "", "週間": "",
    "種類": "", "社": "", "章": "", "席": "", "周": "", "世紀": "", "頭": "", "通": "", "点": "", "着": "",
    "丁": "", "等": "", "体": "", "通り": "", "対": "", "戦": "",
}
GEMINATES = {"一": "kstp", "六": "kp", "八": "kstp", "十": "kstp", "百": "kp"}
# Before these, 四, 七 and 九 have fixed forms: 四時 よじ, 九時 くじ, 四月 しがつ.
FIXED_BEFORE = {"時": {"四": "よ", "七": "しち", "九": "く"}, "時間": {"四": "よ", "九": "く"},
                "月": {"四": "し", "七": "しち", "九": "く"}, "時半": {"四": "よ", "七": "しち", "九": "く"}}
FORMS = {"四": ("よん", "よ", "し"), "七": ("なな", "しち"), "九": ("きゅう", "く")}
ROW = {**dict.fromkeys("かきくけこ", "k"), **dict.fromkeys("さしすせそ", "s"),
       **dict.fromkeys("たちつてと", "t"), **dict.fromkeys("はひふへほ", "p")}
BASE_END = {"一": "ち", "六": "く", "八": "ち", "百": "く"}
DIGIT_KANJI = dict(zip("0123456789０１２３４５６７８９", "〇一二三四五六七八九〇一二三四五六七八九"))
NUMERAL = re.compile(r"^[〇一二三四五六七八九十百千万億兆何数]+$")  # 数 as in 数分 すうふん


def _number_end(words, i):
    """The last part of the number that ends at words[i - 1], as the kanji it is said as
    (一 for 1, 十 for 10, 百 for 300), and the index of that word if it is a kanji numeral."""
    j = i - 1
    if NUMERAL.match(words[j][0]):
        return words[j][0][-1], j
    digits = ""
    while j >= 0 and words[j][0] in DIGIT_KANJI:
        digits = words[j][0] + digits
        j -= 1
    if not digits:
        return None, None
    digits = unicodedata.normalize("NFKC", digits).lstrip("0")
    zeros = len(digits) - len(digits.rstrip("0"))
    if not digits:
        return None, None
    if zeros == 0:
        return DIGIT_KANJI[digits[-1]], None
    return {1: "十", 2: "百", 3: "千"}.get(zeros, "万"), None


def numbers(words):
    """Counters read as said after the number before them (see COUNTERS)."""
    out = list(words)
    for i, (surf, reading, pos) in enumerate(words):
        if i and surf == "月" and words[i - 1][0] in DIGIT_KANJI:
            out[i] = (surf, "がつ", pos)  # 4月 is a month: MeCab reads it 4つき now and then
            continue
        if i and surf == "日" and words[i - 1][0] == "四" and out[i - 1][1] in ("よ", "よん"):
            out[i - 1] = (words[i - 1][0], "よっ", words[i - 1][2])  # 十四日 じゅうよっか
            out[i] = (surf, "か", pos)
            continue
        if i and surf in FIXED_BEFORE and NUMERAL.match(words[i - 1][0]):
            n, num, p = out[i - 1]
            want = FIXED_BEFORE[surf].get(n[-1])
            if want and (surf != "月" or reading == "がつ"):
                for form in FORMS[n[-1]]:
                    if num.endswith(form):
                        out[i - 1] = (n, num[:-len(form)] + want, p)
                        break
            continue
        if i == 0 or surf not in COUNTERS or not reading:
            continue
        last, k = _number_end(words, i)
        if last is None:
            continue
        kind = COUNTERS[surf]
        # The counter's own first sound, unvoiced: ぽん, ぼん -> ほん.
        head = UNVOICE.get(reading[0], reading[0])
        row = ROW.get(head)
        if k is not None:  # a kanji numeral: its own end too (いち/いっ, しち -> なな, く -> きゅう)
            num = out[k][1]
            if last in BASE_END and num.endswith("っ"):
                num = num[:-1] + BASE_END[last]
            elif last == "十" and num.endswith(("じっ", "じゅっ")):
                num = num[:num.rfind("じ")] + "じゅう"
            elif last == "七" and num.endswith("しち"):
                num = num[:-2] + "なな"
            elif last == "九" and num.endswith("く") and not num.endswith("きゅう"):
                num = num[:-1] + "きゅう"
            elif last == "四" and num.endswith(("よ", "し")):
                num = num[:-1] + "よん"
            if row and row in GEMINATES.get(last, ""):
                num = num[:-1] + "っ"
            out[k] = (out[k][0], num, out[k][2])
            ends = num[-1:]
        else:  # digits stay as typed; only the counter follows how the number is said
            ends = ("っ" if row and row in GEMINATES.get(last, "") else
                    "ん" if last in "三四千万" else "")
        new = head + reading[1:]
        if row == "p" and ends == "っ":
            new = chr(ord(head) + 2) + reading[1:]
        elif ends == "ん" and last != "四" and kind == "b":
            new = chr(ord(head) + 1) + reading[1:]
        elif ends == "ん" and kind == "p" and (last != "四" or surf == "分"):
            new = chr(ord(head) + 2) + reading[1:]
        out[i] = (surf, new, pos)
    # A number ends in っ only before a k, s, t or p sound: 一位 is いちい, not いっい.
    for i, (surf, reading, pos) in enumerate(out):
        if pos == "数詞" and reading.endswith("っ") and NUMERAL.match(surf):
            after = out[i + 1][1][:1] if i + 1 < len(out) else ""
            if after not in BEFORE_SMALL_TSU:
                for small, full in UNDO_SMALL_TSU:
                    if reading.endswith(small):
                        out[i] = (surf, reading[:-len(small)] + full, pos)
                        break
    return out


BEFORE_SMALL_TSU = set("かきくけこさしすせそたちつてとぱぴぷぺぽ")
UNDO_SMALL_TSU = [("じゅっ", "じゅう"), ("じっ", "じゅう"), ("ゃっ", "ゃく"), ("いっ", "いち"), ("ろっ", "ろく"),
                  ("はっ", "はち")]
# Whole forms of words UniDic lists only with a final っ (立 りっ as in 立派, 絶 ぜっ as in 絶対).
WHOLE = {"立": "りつ", "絶": "ぜつ"}


def whole_form(surf, reading, f):
    """The whole form of a reading MeCab cut short with a final っ, or None. UniDic says what
    was cut in fType: ツ促 for 実 じつ -> じっ, ク促 for 直 ちょく -> ちょっ, and 促音添加形 when
    a っ was added (三 み -> みっ)."""
    if not reading.endswith("っ"):
        return None
    ftype, fform = (f[15], f[16]) if len(f) > 16 else ("*", "*")
    if fform == "促音添加形":
        return reading[:-1]
    if fform == "促音形" and len(ftype) >= 2 and ftype[1] == "促" and KANA.match(ftype[0]):
        return reading[:-1] + kata_to_hira(ftype[0])
    return WHOLE.get(surf)


def no_small_tsu_before_vowels(words, before, whole):
    """A word ends in a small っ only before a k, s, t or p sound. Where one does not (実年齢
    read じっねんれい, or 年月を ねんがっを after a learned rule), take the reading from before
    the learned rules, or else the whole form (whole_form)."""
    out = list(words)
    for i, (surf, reading, pos) in enumerate(words):
        if not reading.endswith("っ") or not KANJI.search(surf):
            continue
        after = words[i + 1][1][:1] if i + 1 < len(words) else None
        if after and (after in BEFORE_SMALL_TSU or (surf == "絶" and after in "っッ")):  # 絶っ対 ぜっったい
            continue
        if not before[i][1].endswith("っ"):
            out[i] = (surf, before[i][1], pos)
        elif whole[i]:
            out[i] = (surf, whole[i], pos)
    return out


NOUNS = ("名詞", "副詞可能", "固有名詞", "数詞")
# 今 is こん only before these (今年度, 今シーズン, 今大会); before anything else it is いま
# (今話題の, 今一度, 今自分が), which MeCab often gets wrong.
KON_BEFORE = {"年度", "シーズン", "大会", "国会", "世紀", "学期", "議会", "シリーズ", "作品", "調査", "定例",
              "委員", "キャンペーン", "四半", "半", "期", "季", "場所", "総選挙", "選挙", "公演", "事件", "決算",
              "年末", "年内", "月末", "年度末", "会期", "改正", "計画", "般", "次", "大戦", "企画", "イベント",
              "ツアー", "プロジェクト", "モデル", "セール", "レース", "作", "定期", "総会", "臨時", "通常", "第",
              "度", "晩", "夜", "週", "月", "回", "後", "日", "年"}  # in case MeCab splits 今度, 今晩
# Japanese islands MeCab reads 島 とう after (石垣島 いしがきじま); とう stays after foreign
# names (バリ島), 無人, 人工, and the islands whose name is とう (与論島, 礼文島, 利尻島).
ISLANDS = {"石垣": "じま", "淡路": "しま", "屋久": "しま", "西表": "じま", "八丈": "じま", "伊江": "じま",
           "竹富": "じま", "与那国": "じま", "三宅": "じま", "喜界": "じま", "沖永良部": "じま", "伊良部": "じま",
           "鳩間": "じま", "渡嘉敷": "じま", "波照間": "じま", "能古": "しま", "久高": "じま", "大久野": "しま",
           "西中": "じま", "日間賀": "じま", "黒霧": "しま", "弁天": "じま", "軍艦": "じま", "八景": "じま",
           "宮古": "じま", "久米": "じま", "江田": "じま", "生口": "じま", "直": "しま", "徳之": "しま"}


def typed_forms(words):
    """Readings as people type them, where UniDic picks a form they rarely do."""
    out = []
    for i, (surf, reading, pos) in enumerate(words):
        after = words[i + 1][0] if i + 1 < len(words) else ""
        reading = TYPED_FORM.get((surf, reading), reading)
        if surf == "何" and reading == "なん" and after in NANI_BEFORE:
            reading = "なに"
        elif surf == "他" and reading == "た" and after in HOKA_BEFORE:
            reading = "ほか"
        elif surf.startswith("言") and reading.startswith("ゆ"):
            reading = "い" + reading[1:]  # 言う is いう; ゆう is how it sounds
        elif surf.startswith("入") and reading.startswith("はい") and i >= 2 \
                and words[i - 1][0] == "に" and words[i - 2][0] == "気":
            reading = reading[1:]  # 気に入る: きにいる
        elif surf == "一日" and reading == "ついたち" and not (i and words[i - 1][0].endswith("月")):
            reading = "いちにち"  # the first of the month only after one (四月一日)
        elif surf == "家" and reading == "いえ" and i and words[i - 1][0] == "お":
            reading = "うち"  # お家
        elif surf == "問" and reading == "とい" and i and words[i - 1][2] in NOUNS:
            reading = "もん"  # 過去問 かこもん
        elif surf == "禍" and reading == "わざわい" and i and words[i - 1][2] in NOUNS:
            reading = "か"  # コロナ禍 ころなか
        elif surf == "色" and reading == "しょく" and i and KATAKANA.match(words[i - 1][0]):
            reading = "いろ"  # クリーム色 くりーむいろ
        elif surf == "直" and reading.startswith("ちょ") and after == "に":
            reading = "じか"  # 直に じかに
        elif surf == "立" and after == "役者":
            reading = "たて"  # 立役者 たてやくしゃ
        elif surf == "月" and after == "日" and i and words[i - 1][0].endswith("年"):
            reading = "がっ"  # 生年月日 せいねんがっぴ
        elif surf == "日" and i >= 2 and words[i - 1][0] == "月" and words[i - 2][0].endswith("年"):
            reading = "ぴ"
        elif surf == "対手" and i and words[i - 1][0] == "絶":
            reading = "たいて"  # 絶対手に入れる: MeCab cuts it 絶 + 対手 (あいて)
        elif surf == "得" and (i and words[i - 1][0] == "知っ"
                              or i >= 2 and words[i - 1][0] == "っ" and words[i - 2][0] == "知"):
            reading = "とく"  # 知っ得 しっとく
        elif surf == "知" and after == "っ" and i + 2 < len(words) and words[i + 2][0] == "得":
            reading = "し"
        elif surf == "新" and i and words[i - 1][0] == "真っ":
            reading = "さら"  # 真っ新 まっさら
        elif surf == "今" and reading == "こん" and after not in KON_BEFORE \
                and not (after == "大" and i + 2 < len(words) and words[i + 2][0] == "会"):
            reading = "いま"
        elif surf == "島" and reading == "とう" and i and words[i - 1][0] in ISLANDS:
            reading = ISLANDS[words[i - 1][0]]
        elif surf == "手" and reading == "しゅ" and (
                after == "荷物" or (i and words[i - 1][0] == "番")
                or (i and HIRAGANA.match(words[i - 1][0][-1]) and KANJI.search(words[i - 1][0]))
                or (after == "に" and i + 2 < len(words) and words[i + 2][0].startswith("入"))):
            reading = "て"  # 引き取り手, 2番手, 手荷物, 是非手に入れたい (運転手 stays しゅ)
        elif surf == "父" and reading == "とう" and after == "上":
            reading = "ちち"  # お父上
        out.append((surf, reading, pos))
    return out


FURIGANA = re.compile(r"\[([^|\]]+)\|([^\]]+)\]")


def furigana_units(marked: str):
    """Tatoeba's furigana as [(text, reading)]: one unit per kanji where each has its own
    reading (`[場所|ば|しょ]`), one per group where they share one (`[今日|きょう]`), and one per
    other character."""
    units, pos = [], 0
    for m in FURIGANA.finditer(marked):
        units += [(c, kata_to_hira(c)) for c in marked[pos:m.start()]]
        kanji, readings = m.group(1), m.group(2).split("|")
        readings = [kata_to_hira(r) for r in readings]
        if units and units[-1][0] in "ヶヵ" and readings[0][:1] in ("か", "が"):
            units[-1] = (units[-1][0], "")  # ヶ[月|かげつ]: the furigana after it reads it too
        if len(readings) == len(kanji):
            units += list(zip(kanji, readings))
        else:
            units.append((kanji, "".join(readings)))
        pos = m.end()
    units += [(c, kata_to_hira(c)) for c in marked[pos:]]
    return units


def from_furigana(marked: str):
    """Tatoeba's furigana, `[場所|ば|しょ]に[行|い]く`, as (text, hiragana reading)."""
    units = furigana_units(marked)
    return "".join(t for t, _ in units), "".join(r for _, r in units)


def aligned(words, units):
    """For each word, the furigana over the same characters, or None where the word does not
    start and end at furigana boundaries."""
    at, pos = {0: 0}, 0
    for i, (t, _) in enumerate(units):
        pos += len(t)
        at[pos] = i + 1
    out, start = [], 0
    for surf, _, _ in words:
        end = start + len(surf)
        out.append("".join(r for _, r in units[at[start]:at[end]]) if start in at and end in at else None)
        start = end
    return out
