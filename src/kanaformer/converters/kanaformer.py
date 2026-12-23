"""kanaformer itself: a finished training run from <cache>/runs, as `kanaformer-RUN`.

It reads hiragana and up to 64 characters of the text before the cursor, and its first answer
is the most likely text, one character at a time (greedy, half precision on the graphics card).
"""

import json

from kanaformer.converters import Converter, sha256
from kanaformer.paths import cache


class Kanaformer(Converter):
    uses_context = True

    def __init__(self, run):
        self.name, self.run = f"kanaformer-{run}", run
        self.folder = cache("runs") / run
        if not (self.folder / "model.pt").exists():
            raise SystemExit(f"no finished run called {run} in {self.folder.parent}")

    def describe(self):
        config = json.loads((self.folder / "config.json").read_text())
        s = config["settings"]
        return {"about": f"kanaformer {self.run}, {config['parameters'] / 1e6:.1f}M parameters, "
                         f"{s['hours']:g} hours of training (stage 4)",
                "model": self.run, "model_sha256": sha256(self.folder / "model.pt"),
                "settings": "graphics card, bf16, greedy; left context, at most 64 characters"}

    def convert(self, cases):
        from kanaformer.train import measure
        model = measure.load(self.run)
        return measure.convert(model, [measure.source(c.reading, c.context) for c in cases])
