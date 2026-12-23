"""mitsume-v1 (sizumita/mitsume-engine, Apache-2.0), run on the CPU.

The engine is cloned into <cache>/baselines/mitsume/src by tools/baselines/build.sh, which
adds one small program to it, `kanaformer-dump` (tools/baselines/kanaformer-dump.rs), which prints the
first answer for every item with the same settings as mitsume's own evaluator. mitsume
reads katakana and uses the text before the cursor.

- mitsume-medium: mitsume-v1-medium (252.5M parameters, the most accurate)
- mitsume-xsmall: mitsume-v1-xsmall (27.6M, close to the size JIME can ship)
"""

import json
import subprocess
import tempfile

from kanaformer.converters import Converter, sha256
from kanaformer.paths import cache

ROOT = cache("baselines", "mitsume")
SRC = ROOT / "src"
BIN = SRC / "target/release/kanaformer-dump"
# Parameter counts read from model.safetensors.
ABOUT = {"mitsume-v1-medium": "mitsume-v1-medium, 252.5M parameters",
         "mitsume-v1-xsmall": "mitsume-v1-xsmall, 27.6M parameters"}


def katakana(text):
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in text)


class Mitsume(Converter):
    uses_context = True

    def __init__(self, size):
        self.name = f"mitsume-{size}"
        self.model = ROOT / "models" / f"mitsume-v1-{size}"

    def describe(self):
        commit = subprocess.run(["git", "-C", str(SRC), "rev-parse", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
        return {"about": ABOUT[self.model.name], "engine_commit": commit, "model": self.model.name,
                "model_sha256": sha256(self.model / "model.safetensors"),
                "settings": "CPU, q8_0 CharLM (mitsume-ggml-eval defaults), 5 candidates"}

    def convert(self, cases):
        if not BIN.exists():
            subprocess.run(["cargo", "build", "--release", "-p", "mitsume-ggml", "--bin", "kanaformer-dump"],
                           cwd=SRC, check=True)
        items = [{"input": katakana(c.reading), "context_text": c.context} for c in cases]
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False)
            f.flush()
            out = subprocess.run([str(BIN), str(self.model), f.name], capture_output=True, text=True,
                                 check=True).stdout
        answers = [json.loads(line) for line in out.splitlines() if line.startswith('"')]
        if len(answers) != len(cases):
            raise RuntimeError(f"{self.name}: {len(answers)} answers for {len(cases)} cases")
        return answers


CONVERTERS = {
    "mitsume-medium": lambda: Mitsume("medium"),
    "mitsume-xsmall": lambda: Mitsume("xsmall"),
}
