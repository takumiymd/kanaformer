"""How good a model is while the design is being chosen.

- web loss: the average surprise (in nats a character) at the text of held-out web sites;
- web pieces: how many of them it converts right with its first answer, half of them cut
  from the middle of a sentence and half with the text before the cursor, like AJIMEE;
- dev2, everyday2, heldout2: the development exams, scored like every other converter.

The milestone exams (test2, AJIMEE) are never used here.

Usage, for a finished run:
    python -m kanaformer.train.measure NAME
"""

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from kanaformer import exams, score, vocab
from kanaformer.model import Config, Kanaformer
from kanaformer.paths import cache
from kanaformer.train import data

WEB_CASES = 4000  # for the loss; the first WEB_CONVERTED are converted too
WEB_CONVERTED = 2000
FULL = ("dev2", "everyday2", "heldout2")


def web():
    """Examples from the held-out sites: always the same ones."""
    path = cache("trials") / "web.npz"
    if not path.exists():
        rng = np.random.default_rng(2026)
        mix = data.Mix(piece_share=0.5, context_share=0.5, supervised_share=0)
        groups, sources, targets = data.all_groups(), [], []
        for g in rng.permutation(len(groups)):
            part = data.from_group(*groups[g], held_out=True)
            # at most 5 sentences of a row group's few held-out documents, so no site decides
            which = rng.permutation(part.usable)[:5]
            if len(which):
                s, t = part.examples(which, rng, mix)
                sources += s
                targets += t
            if len(sources) >= WEB_CASES:
                break
        e = data.Examples(sources[:WEB_CASES], targets[:WEB_CASES])
        np.savez(path, src=e.src, src_off=e.src_off, tgt=e.tgt, tgt_off=e.tgt_off)
    z = np.load(path)
    return [(z["src"][z["src_off"][i]:z["src_off"][i + 1]], z["tgt"][z["tgt_off"][i]:z["tgt_off"][i + 1]])
            for i in range(len(z["src_off"]) - 1)]


def source(reading, context="", max_context=64):
    """What the model is given for one conversion."""
    context = vocab.encode(context)[-max_context:] if context else np.zeros(0, np.uint16)
    return np.concatenate([[vocab.CTX], context, [vocab.KANA], vocab.encode(reading)]).astype(np.uint16)


@torch.no_grad()
def web_loss(model, cases, size=200):
    joined = model.config.kind == "prefix"
    cases = sorted(cases, key=lambda p: len(p[0]) + len(p[1]))
    total = count = 0
    for i in range(0, len(cases), size):
        a, b, wanted = (torch.from_numpy(x).cuda() for x in
                        (data.collate_joined if joined else data.collate)(cases[i:i + size]))
        with torch.autocast("cuda", torch.bfloat16):
            keep = wanted != vocab.PAD
            scores = model.logits(model(a, b)[keep])
        total += F.cross_entropy(scores.float(), wanted[keep], reduction="sum").item()
        count += int(keep.sum())
    return total / count


def convert(model, sources, size=200):
    order = sorted(range(len(sources)), key=lambda i: len(sources[i]))
    out = [None] * len(sources)
    for i in range(0, len(order), size):
        part = order[i:i + size]
        with torch.autocast("cuda", torch.bfloat16):
            for j, text in zip(part, model.convert([sources[k] for k in part])):
                out[j] = text
    return out


def web_cases(n):
    """The web examples as exam cases: (cases, sources, whether each is a piece with context)."""
    chars = vocab.characters()
    cases, sources = [], []
    for i, (s, t) in enumerate(web()[:n]):
        at = int(np.flatnonzero(s == vocab.KANA)[0])
        context = "".join("\n" if x == vocab.NL else "�" if x == vocab.UNK else chars[x] for x in s[1:at])
        cases.append(exams.Case("web", str(i), vocab.decode(s[at + 1:]), [vocab.decode(t)], context=context))
        sources.append(s)
    return cases, sources


def judged(model, cases, sources, path=None):
    actual = convert(model, sources)
    verdicts = [score.judge(c, a) for c, a in zip(cases, actual)]
    if path:
        with open(path, "w", encoding="utf-8") as f:
            f.write("# id\treading\tcontext\taccepted\tactual\tverdict\n")
            for c, a, v in zip(cases, actual, verdicts):
                context = c.context.replace("\n", "⏎")
                f.write(f"{c.id}\t{c.reading}\t{context}\t{' | '.join(c.answers)}\t{a}\t{v}\n")
    r = score.summarize(cases, actual, verdicts)
    return round(100 * r["score"], 2), round(100 * r["exact_rate"], 2)


def exam(model, name, path=None):
    cases = exams.load(name)
    return judged(model, cases, [source(c.reading, c.context) for c in cases], path)


def quick(model, convert=True):
    out = {"web_loss": round(web_loss(model, web()), 4)}
    if convert:
        out["dev2"] = exam(model, "dev2")[0]
    return out


def full(model, folder):
    exams.verify()
    folder.mkdir(exist_ok=True)
    out = {"web_loss": round(web_loss(model, web()), 4)}
    cases, sources = web_cases(WEB_CONVERTED)
    out["web"], out["web_exact"] = judged(model, cases, sources, folder / "web.tsv")
    for name in FULL:
        out[name], out[name + "_exact"] = exam(model, name, folder / f"{name}.tsv")
    return out


def load(name):
    kept = torch.load(cache("runs", name) / "model.pt", map_location="cuda", weights_only=True)
    model = Kanaformer(Config(**kept["config"])).cuda()
    model.load_state_dict(kept["model"])
    return model.eval()


def main() -> int:
    for name in sys.argv[1:]:
        folder = cache("runs", name)
        scores = full(load(name), folder / "answers")
        (folder / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
        print(name, json.dumps(scores))
    return 0


if __name__ == "__main__":
    sys.exit(main())
