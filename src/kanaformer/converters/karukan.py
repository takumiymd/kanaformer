"""karukan (togatoga/karukan, MIT OR Apache-2.0): its jinen-v2 model through llama.cpp.

Run with karukan's own `ajimee-bench` tool, which gives the model the text before the
cursor and the reading in katakana and keeps its greedy answer; this is the number karukan
reports. The model is the one karukan's input method uses by default (jinen-v2-small, q8),
downloaded by karukan from Hugging Face into <cache>/baselines/hf. A throwaway config
folder is used, so no user settings are read.
"""

import json
import os
import subprocess
import tempfile

from kanaformer.converters import Converter
from kanaformer.paths import cache

ROOT = cache("baselines", "karukan")
SRC = ROOT / "src"
BIN = SRC / "target/release/ajimee-bench"


def katakana(text):
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in text)


class Karukan(Converter):
    uses_context = True

    def __init__(self, model):
        self.name = "karukan-" + model.removeprefix("jinen-v2-").removesuffix("-q8")
        self.model = model

    def describe(self):
        commit = subprocess.run(["git", "-C", str(SRC), "rev-parse", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
        return {"about": "jinen-v2-small (Q8_0), 109.5M parameters", "engine_commit": commit, "model": self.model,
                "settings": "karukan ajimee-bench: greedy generation, left context on, n_ctx 512"}

    def convert(self, cases):
        if not BIN.exists():
            subprocess.run(["cargo", "build", "--release", "-p", "karukan-cli", "--bin", "ajimee-bench"],
                           cwd=SRC, check=True)
        items = [{"input": katakana(c.reading), "context_text": c.context,
                  "expected_output": c.answers if c.check == "exact" else [""]} for c in cases]
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = os.path.join(tmp, "items.json"), os.path.join(tmp, "out.json")
            with open(src, "w", encoding="utf-8") as f:
                json.dump(items, f, ensure_ascii=False)
            env = dict(os.environ, HF_HOME=str(cache("baselines", "hf")),
                       XDG_CONFIG_HOME=os.path.join(tmp, "config"))
            subprocess.run([str(BIN), src, "--model", self.model, "--output", dst, "--quiet"],
                           env=env, check=True, stdout=subprocess.DEVNULL)
            with open(dst, encoding="utf-8") as f:
                out = json.load(f)
        results = out["results"] if isinstance(out, dict) else out
        if len(results) != len(cases):
            raise RuntimeError(f"{self.name}: {len(results)} answers for {len(cases)} cases")
        return [r["prediction"] for r in results]


CONVERTERS = {
    "karukan-small": lambda: Karukan("jinen-v2-small-q8"),
}
