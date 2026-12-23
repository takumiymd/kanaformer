"""Scoring a converter's answers.

Main measure, "every word right": an answer counts when it is the expected text, or when
its words are the same words spelled differently (子供 for 子ども, 分かる for わかる). Both
are split into words with MeCab and UniDic and compared by dictionary form (UniDic's
lemma). This is ported from JIME's tools/score_eval.py, so the numbers match JIME's.

Also reported:
- exact: the answer is character for character one of the accepted texts. For AJIMEE this
  is the benchmark's own Acc@1, the number other converters publish.
- CER: character error rate against the closest accepted text (AJIMEE's MinCER).
- mozc: Mozc's own checks; `match` and `notmatch` cases use a regular expression.
"""

import difflib
import re

PUNCT = set("、。！？!?,.　 ")

_tagger = None


def tagger():
    global _tagger
    if _tagger is None:
        import fugashi
        _tagger = fugashi.Tagger()
    return _tagger


def words(text):
    """Dictionary forms of the words in `text`, punctuation left out."""
    out = []
    for w in tagger()(text):
        if w.surface in PUNCT:
            continue
        lemma = getattr(w.feature, "lemma", None) or w.surface
        out.append((w.surface, lemma.split("-")[0]))  # 為る-する: keep the head
    return out


def differences(expected, actual):
    """The (expected, actual) stretches whose words differ; empty when only spelling does."""
    e, a = words(expected), words(actual)
    sm = difflib.SequenceMatcher(a=[x[1] for x in e], b=[x[1] for x in a], autojunk=False)
    return [("".join(x[0] for x in e[i1:i2]), "".join(x[0] for x in a[j1:j2]))
            for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"]


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def judge(case, actual):
    """`exact`, `variant` (same words, other spelling), `wrong`, or for mozc `pass`/`fail`."""
    if actual is None:
        return "wrong"
    if case.check == "match":
        return "pass" if re.fullmatch(case.answers[0], actual) else "fail"
    if case.check == "notmatch":
        return "fail" if re.fullmatch(case.answers[0], actual) else "pass"
    if case.exam == "mozc":
        return "pass" if actual == case.answers[0] else "fail"
    if actual in case.answers:
        return "exact"
    if any(not differences(answer, actual) for answer in case.answers):
        return "variant"
    return "wrong"


def summarize(cases, actuals, verdicts):
    n = len(cases)
    if cases and cases[0].exam == "mozc":
        passed = sum(v == "pass" for v in verdicts)
        return {"cases": n, "passed": passed, "score": passed / n}
    exact = sum(v == "exact" for v in verdicts)
    variant = sum(v == "variant" for v in verdicts)
    chars = errors = 0
    for case, actual in zip(cases, actuals):
        best = min(case.answers, key=lambda ans: levenshtein(ans, actual or ""))
        chars += len(best)
        errors += levenshtein(best, actual or "")
    return {"cases": n, "exact": exact, "variant": variant, "right_words": exact + variant,
            "score": (exact + variant) / n, "exact_rate": exact / n, "cer": errors / max(1, chars)}
