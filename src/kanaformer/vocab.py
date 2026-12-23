"""The characters kanaformer knows, as numbers.

manifests/vocab.txt lists them, one per line, after the special tokens: the characters that
make up 99.99% of the training text plus every character of the readings (manifests/
text_chars.txt and reading_chars.txt, counted in stage 3). Full-width letters and digits are
folded into ordinary ones (ＡＢＣ -> ABC) on the way in; JIME can offer the wide forms itself.
The line number is the token, so the file never changes once a model is trained with it.

Usage (once):
    python -m kanaformer.vocab
"""

import functools
import sys

import numpy as np

from kanaformer.paths import MANIFESTS

SPECIAL = ["<pad>", "<ctx>", "<kana>", "<out>", "<eos>", "<unk>", "<nl>"]
PAD, CTX, KANA, OUT, EOS, UNK, NL = range(len(SPECIAL))
NL_CHAR = "\ue000"  # stands for "a new line starts here" in text on its way to tokens
WIDE = {c: c - 0xFEE0 for c in [*range(0xFF10, 0xFF1A), *range(0xFF21, 0xFF3B), *range(0xFF41, 0xFF5B)]}


def fold(text: str) -> str:
    return text.translate(WIDE)


@functools.cache
def characters() -> list:
    return (MANIFESTS / "vocab.txt").read_text(encoding="utf-8").rstrip("\n").split("\n")


@functools.cache
def table() -> np.ndarray:
    """Token of every Unicode character (UNK where there is none)."""
    lut = np.full(0x110000, UNK, dtype=np.uint16)
    for i, c in enumerate(characters()):
        if i >= len(SPECIAL):
            lut[ord(c)] = i
    for wide, plain in WIDE.items():
        lut[wide] = lut[plain]
    lut[ord(NL_CHAR)] = NL
    lut[ord("\n")] = NL
    return lut


def encode(text: str) -> np.ndarray:
    return table()[np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)]


def decode(tokens) -> str:
    chars = characters()
    return "".join(chars[t] for t in tokens if t >= len(SPECIAL))


def size() -> int:
    return len(characters())


def main() -> int:
    counts = {}
    for name in ("text_chars.txt", "reading_chars.txt"):
        for line in (MANIFESTS / name).read_text(encoding="utf-8").split("\n"):
            if line:
                c, n = line.split("\t")
                counts[fold(c)] = counts.get(fold(c), 0) + int(n)
    order = sorted(counts, key=lambda c: (-counts[c], c))
    path = MANIFESTS / "vocab.txt"
    if path.exists():
        raise SystemExit(f"{path} exists; models depend on it, so it is never rewritten")
    path.write_text("\n".join(SPECIAL + order) + "\n", encoding="utf-8")
    print(f"{len(order)} characters and {len(SPECIAL)} special tokens in {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
