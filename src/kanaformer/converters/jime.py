"""JIME, through `jime eval --tsv` (no user history; see JIME's src/benchmark.rs).

- jime: the build in the JIME checkout (`../jime`, or `$KANAFORMER_JIME`); run
  `cargo build --release` there first
- jime-nov16: JIME as built on 2026-11-16, with 0.2.0's accuracy work
- jime-branch: a development build of 2026-12-17, between 0.2.0 and 0.9.0, without a language
  model
- jime-branch-rinna: the same with a fine-tuned rinna japanese-gpt2-xsmall ranking its
  sentences (JIME_MODEL)
- jime-dec17, jime-dec17-rinna: the same build later that day, when a reading may start with a
  particle or an ending (に行く after committing 駅まで)

The dated builds were never published. Each was copied to <cache>/baselines/jime/NAME/jime
when it was first measured, the rinna model to <cache>/baselines/jime/rinna-model.bin, and
results/NAME.json has their sha256.
"""

import os
import subprocess
import tempfile

from kanaformer import paths
from kanaformer.converters import Converter, sha256
from kanaformer.paths import cache

ABOUT = {
    "jime": "JIME, the build in the JIME checkout",
    "jime-nov16": "JIME as built on 2026-11-16, no language model",
    "jime-branch": "JIME development build of 2026-12-17 (before 0.9.0), no language model",
    "jime-branch-rinna": "JIME development build of 2026-12-17 (before 0.9.0) + a fine-tuned rinna japanese-gpt2-xsmall",
    "jime-dec17": "JIME development build, later on 2026-12-17 (readings may start with a particle), no language model",
    "jime-dec17-rinna": "JIME development build, later on 2026-12-17 (readings may start with a particle) + the fine-tuned rinna model",
}


def _frozen(name):
    return cache("baselines", "jime", name) / "jime"


def _rinna():
    return cache("baselines", "jime") / "rinna-model.bin"


class Jime(Converter):
    def __init__(self, name, binary, model=None):
        self.name, self.binary, self.model = name, binary, model
        for path in (binary, model):
            if path and not path.exists():
                hint = ("run `cargo build --release` in the JIME checkout" if name == "jime"
                        else "a dated build that was never published; see converters/jime.py")
                raise SystemExit(f"{name}: {path} is missing ({hint})")

    def describe(self):
        out = {"about": ABOUT[self.name], "binary": str(self.binary), "binary_sha256": sha256(self.binary),
               "settings": "jime eval --tsv: no user history, first candidate"}
        if self.model:
            out.update(model=str(self.model), model_sha256=sha256(self.model))
        return out

    def convert(self, cases):
        env = dict(os.environ, JIME_MODEL=str(self.model) if self.model else "")
        env.pop("JIME_LEARNED", None)
        env.pop("JIME_NEURAL_SOCKET", None)
        with tempfile.NamedTemporaryFile("w", suffix=".tsv", encoding="utf-8") as f:
            for case in cases:
                f.write(f"{case.reading}\t{case.answers[0] if case.check == 'exact' else 'x'}\n")
            f.flush()
            out = subprocess.run([str(self.binary), "eval", "--tsv", f.name], env=env,
                                 capture_output=True, text=True, check=True).stdout
        rows = [line.split("\t") for line in out.splitlines() if line.count("\t") == 2]
        if len(rows) != len(cases) or any(r[0] != c.reading for r, c in zip(rows, cases)):
            raise RuntimeError(f"{self.name}: {len(rows)} answers for {len(cases)} cases, or out of order")
        return [r[2] for r in rows]


CONVERTERS = {
    "jime": lambda: Jime("jime", paths.jime() / "target" / "release" / "jime"),
    "jime-nov16": lambda: Jime("jime-nov16", _frozen("jime-nov16")),
    "jime-branch": lambda: Jime("jime-branch", _frozen("jime-branch")),
    "jime-branch-rinna": lambda: Jime("jime-branch-rinna", _frozen("jime-branch-rinna"), _rinna()),
    "jime-dec17": lambda: Jime("jime-dec17", _frozen("jime-dec17")),
    "jime-dec17-rinna": lambda: Jime("jime-dec17-rinna", _frozen("jime-dec17-rinna"), _rinna()),
}
