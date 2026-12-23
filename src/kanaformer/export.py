"""A trained model as one file for JIME, which runs it on the CPU (JIME's src/kanaformer.rs).

    python -m kanaformer.export RUN OUT.bin [--check N]

Every matrix is stored in 8 bits with one scale per row (its largest weight / 127), which
makes the file a quarter of the size and costs almost nothing in accuracy; `--check` converts
the first N cases of dev2 and everyday2 with the 8-bit weights and with the trained ones and
says how often they agree. Vectors (norms, places) stay in 32 bits.

Layout, little-endian: "KANAFM01"; eight u32 (vocabulary, width, heads, encoder layers,
decoder layers, feed-forward width, places, rotary positions); u32 length and JSON about the
model; for each token, u32 length and its character in UTF-8 (empty for the special tokens);
then the weights in the order of `parts`. A matrix is its row scales (f32) and then its rows
(i8).
"""

import argparse
import hashlib
import json
import struct
import sys

import numpy as np
import torch

from kanaformer import vocab
from kanaformer.model import PLACES, Config, Kanaformer
from kanaformer.paths import cache

MAGIC = b"KANAFM01"
ROTARY = 512  # positions the model has rotary angles for (model.py)


def quantized(w):
    """(row scales, 8-bit rows) of a matrix."""
    w = w.detach().float().cpu()
    scale = w.abs().amax(1).clamp(min=1e-12) / 127
    return scale, (w / scale[:, None]).round().clamp(-127, 127).to(torch.int8)


def parts(model):
    """(kind, tensor) in the order the file has them."""
    def attention(a):
        return [("matrix", a.q.weight), ("matrix", a.k.weight), ("matrix", a.v.weight), ("matrix", a.out.weight),
                ("vector", a.q_norm.weight), ("vector", a.k_norm.weight)]

    def layer(x):
        out = [("vector", x.attn_norm.weight), *attention(x.attn)]
        if x.cross is not None:
            out += [("vector", x.cross_norm.weight), *attention(x.cross)]
        return out + [("vector", x.ff_norm.weight), ("matrix", x.ff.gate.weight), ("matrix", x.ff.up.weight),
                      ("matrix", x.ff.out.weight)]

    out = [("matrix", model.chars.weight), ("vector", model.kana_place.weight), ("vector", model.text_place.weight)]
    for x in model.encoder:
        out += layer(x)
    out.append(("vector", model.encoder_norm.weight))
    for x in model.decoder:
        out += layer(x)
    return out + [("vector", model.norm.weight)]


def as_8_bits(model):
    """The model with every matrix rounded as the file stores it."""
    for kind, t in parts(model):
        if kind == "matrix":
            scale, q = quantized(t)
            t.data.copy_((q.float() * scale[:, None]).to(t.dtype))
    return model


def load(run, device="cpu"):
    path = cache("runs", run) / "model.pt"
    kept = torch.load(path, map_location=device, weights_only=True)
    model = Kanaformer(Config(**kept["config"])).to(device)
    model.load_state_dict(kept["model"])
    return model.eval(), kept, path


def export(run, out):
    model, kept, path = load(run)
    c = model.config
    if c.kind != "encdec":
        raise SystemExit("JIME runs the encoder-decoder design only")
    about = {"name": f"kanaformer-{run}", "parameters": model.parameters_count(),
             "trained_hours": round(kept["state"]["seconds"] / 3600, 2), "examples_seen": kept["state"]["examples"],
             "model_pt_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "license": "MIT"}
    blob = json.dumps(about, ensure_ascii=False).encode()
    with open(out, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<8I", c.vocab, c.width, c.heads, c.encoder_layers, c.decoder_layers, c.hidden, PLACES,
                            ROTARY))
        f.write(struct.pack("<I", len(blob)) + blob)
        for i, ch in enumerate(vocab.characters()):
            b = b"" if i < len(vocab.SPECIAL) else ch.encode()
            f.write(struct.pack("<I", len(b)) + b)
        for kind, t in parts(model):
            if kind == "matrix":
                scale, q = quantized(t)
                f.write(scale.numpy().astype("<f4").tobytes())
                f.write(q.numpy().tobytes())
            else:
                f.write(t.detach().float().cpu().numpy().astype("<f4").tobytes())
    return about


def check(run, n):
    """How often the 8-bit model's first answer is the trained one's, on the practice exams."""
    from kanaformer import exams
    from kanaformer.train.measure import source
    torch.set_num_threads(8)
    full, _, _ = load(run)
    small = as_8_bits(load(run)[0])
    for name in ("dev2", "everyday2"):
        cases = exams.load(name)[:n]
        sources = [source(c.reading, c.context or "") for c in cases]
        a, b = [], []
        for i in range(0, len(sources), 100):
            a += full.convert(sources[i:i + 100])
            b += small.convert(sources[i:i + 100])
        same = sum(x == y for x, y in zip(a, b))
        print(f"{name}: the 8-bit model agrees on {same} of {len(a)}")
        for x, y, c in [(x, y, c) for x, y, c in zip(a, b, cases) if x != y][:5]:
            print(f"  {c.reading}: {x} / {y}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--check", type=int, default=0, metavar="N")
    args = ap.parse_args()
    about = export(args.run, args.out)
    print(json.dumps(about, ensure_ascii=False))
    if args.check:
        check(args.run, args.check)
    return 0


if __name__ == "__main__":
    sys.exit(main())
