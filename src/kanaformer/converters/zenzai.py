"""azooKey's converter with Zenzai (azooKey/AzooKeyKanaKanjiConverter, MIT; zenz models CC BY-SA 4.0).

Built in <cache>/baselines/zenzai/src with the ZenzaiCPU trait against llama.cpp b4846 from
azooKey's fork (fkunn1326/llama.cpp, which adds the zenz tokenizer), and run through its
`anco evaluate` command with the default settings (10-best search, no limit on Zenzai's
checks) and the text before the cursor. Only candidates that cover the whole reading count,
as in `anco evaluate`.

- zenzai-small: zenz-v3.2-small (Q5_K_M gguf), the newest small model
"""

import json
import os
import subprocess
import tempfile

from kanaformer.converters import Converter, sha256
from kanaformer.paths import cache

ROOT = cache("baselines", "zenzai")
SRC = ROOT / "src"
LLAMA = ROOT / "llama.cpp" / "build" / "bin"


def anco():
    out = subprocess.run(["swift", "build", "-c", "release", "--show-bin-path"], cwd=SRC,
                         capture_output=True, text=True, check=True).stdout.strip()
    return os.path.join(out, "CliTool")


class Zenzai(Converter):
    uses_context = True

    def __init__(self, model_dir):
        self.name = "zenzai-" + model_dir.removeprefix("zenz-v3.2-")
        self.model = ROOT / "models" / model_dir / "ggml-model-Q5_K_M.gguf"

    def describe(self):
        commit = subprocess.run(["git", "-C", str(SRC), "rev-parse", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
        return {"about": "zenz-v3.2-small (Q5_K_M), 95.1M parameters", "engine_commit": commit,
                "model": str(self.model.relative_to(ROOT)),
                "model_sha256": sha256(self.model),
                "settings": "anco evaluate defaults: config_n_best 10, unlimited Zenzai inference, left context"}

    def convert(self, cases):
        items = [{"query": c.reading, "answer": c.answers if c.check == "exact" else [""], "tag": [],
                  "left_context": c.context or None} for c in cases]
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = os.path.join(tmp, "items.json"), os.path.join(tmp, "out.json")
            with open(src, "w", encoding="utf-8") as f:
                json.dump(items, f, ensure_ascii=False)
            env = dict(os.environ, LD_LIBRARY_PATH=str(LLAMA), HOME=tmp)
            subprocess.run([anco(), "evaluate", src, "--zenz", str(self.model), "--output", dst],
                           env=env, check=True, stdout=subprocess.DEVNULL, cwd=tmp)
            with open(dst, encoding="utf-8") as f:
                out = json.load(f)
        results = out["items"]
        if len(results) != len(cases):
            raise RuntimeError(f"{self.name}: {len(results)} answers for {len(cases)} cases")
        return [r["outputs"][0]["text"] if r["outputs"] else None for r in results]


CONVERTERS = {"zenzai-small": lambda: Zenzai("zenz-v3.2-small")}
