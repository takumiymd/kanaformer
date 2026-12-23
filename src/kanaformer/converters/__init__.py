"""Converters that kanaformer is measured against (and, later, kanaformer itself).

Each one takes a list of exam cases and returns its first answer for every case, in order.
"""

import hashlib
from pathlib import Path


class Converter:
    name = "?"
    uses_context = False  # whether it reads the text before the cursor (AJIMEE has some)

    def describe(self) -> dict:
        return {}

    def convert(self, cases) -> list:
        raise NotImplementedError


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def get(name: str) -> Converter:
    from kanaformer.converters import jime, mozc, zenzai, karukan, mitsume
    if name.startswith("kanaformer-"):
        from kanaformer.converters.kanaformer import Kanaformer
        return Kanaformer(name.removeprefix("kanaformer-"))
    registry = {}
    for module in (jime, mozc, zenzai, karukan, mitsume):
        registry.update(module.CONVERTERS)
    if name not in registry:
        raise SystemExit(f"unknown converter {name}; known: {', '.join(sorted(registry))}")
    return registry[name]()


def names() -> list:
    from kanaformer.converters import jime, mozc, zenzai, karukan, mitsume
    out = []
    for module in (jime, mozc, zenzai, karukan, mitsume):
        out.extend(module.CONVERTERS)
    return out
