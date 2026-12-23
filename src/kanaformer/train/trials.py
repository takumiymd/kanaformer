"""Stage 4: small models that each answer one question, trained one after the other.

Within a round (t1, t2, ...) every trial gets the same time on the graphics card and changes one
thing from the first, so the scores say what that one thing is worth. Round 1 ran while the card
was held back to 10 TFLOP/s (see card.py), later rounds at its full 26: compare within a round. Finished trials are skipped and a
stopped one continues, so this can be paused and started again at any time:

    make trials      start or continue, in the background (closing the terminal is fine)
    make pause       save and stop
    make progress    what is running and the scores so far

Writes results/trials.md after every trial.
"""

import json
import subprocess
import sys
import time

from kanaformer.paths import RESULTS, cache
from kanaformer.train.card import SLOW

HOURS = 1.25
# Muon, not AdamW: after five minutes the base model's web loss was 0.21 with Muon (0.213 at a
# rate of 1e-3, 0.206 at 3e-3) and 3.05 with AdamW at 1e-3, which had not yet learned to follow
# the kana (2026-12-19).
BASE = {"hours": HOURS, "optimizer": "muon", "muon_lr": 2e-3, "lr": 1e-3,
        "model": {"kind": "encdec", "width": 512, "heads": 8, "encoder_layers": 5, "decoder_layers": 2},
        "mix": {"supervised_share": 0.1}}


def changed(**parts):
    out = json.loads(json.dumps(BASE))
    for key, value in parts.items():
        out[key] = {**out.get(key, {}), **value} if isinstance(value, dict) else value
    return out


LARGER = {"model": {"width": 1024, "heads": 16, "encoder_layers": 12, "decoder_layers": 4},
          "batch_tokens": 6000, "accumulate": 4}

# name -> (what it asks, settings), most important first
TRIALS = {
    "t1-base": ("The starting point: encoder 5 layers, decoder 2", BASE),
    "t1-prefix": ("One stack of 8 layers instead of an encoder and a decoder",
                  changed(model={"kind": "prefix", "encoder_layers": 0, "decoder_layers": 8})),
    "t1-deeper-decoder": ("Encoder 4 layers, decoder 3",
                          changed(model={"encoder_layers": 4, "decoder_layers": 3})),
    "t1-web-only": ("No Tatoeba or Claude sentences", changed(mix={"supervised_share": 0.0})),
    "t1-more-checked": ("30% Tatoeba and Claude sentences", changed(mix={"supervised_share": 0.3})),
    "t1-large": ("Four times the size: encoder 9, decoder 3, width 832",
                 changed(model={"width": 832, "heads": 13, "encoder_layers": 9, "decoder_layers": 3},
                         batch_tokens=8000, accumulate=3)),
    # What size is worth over a longer training: t1-large had seen too little to say.
    "t2-small": ("The starting point for 4 hours at full speed", changed(hours=4.0)),
    "t2-large": ("The large model for 4 hours at full speed",
                 changed(hours=4.0, model={"width": 832, "heads": 13, "encoder_layers": 9, "decoder_layers": 3},
                         batch_tokens=12000, accumulate=2)),
    # How to use the checked sentences (too few for weeks of training at 30%), and the rate.
    "t3-base": ("The starting point for 1 hour at full speed", changed(hours=1.0)),
    "t3-more-checked": ("30% Tatoeba and Claude sentences", changed(hours=1.0, mix={"supervised_share": 0.3})),
    "t3-checked-last": ("None of them at first, half of the last fifth",
                        changed(hours=1.0, mix={"supervised_share": 0.0},
                                finish_at=0.8, finish_mix={"supervised_share": 0.5})),
    "t3-rate-4e-3": ("Twice the learning rate", changed(hours=1.0, muon_lr=4e-3)),
    # A third size, at two lengths, to judge what three weeks would make of each.
    "t3-larger": ("Eight times the size: encoder 12, decoder 4, width 1024", changed(hours=1.0, **LARGER)),
    "t2-larger": ("Eight times the size for 4 hours at full speed", changed(hours=4.0, **LARGER)),
}
ROUND_1_TFLOPS = 9.9  # measured by hand; later runs note it themselves


def rows():
    for name, (question, _) in TRIALS.items():
        folder = cache("runs") / name
        config = json.loads((folder / "config.json").read_text()) if (folder / "config.json").exists() else {}
        scores = json.loads((folder / "scores.json").read_text()) if (folder / "scores.json").exists() else {}
        log = [json.loads(x) for x in (folder / "log.jsonl").read_text().splitlines()] \
            if (folder / "log.jsonl").exists() else []
        steps = [r for r in log if "examples" in r]
        speeds = [r["card_tflops"] for r in log if "card_tflops" in r] or [ROUND_1_TFLOPS] * bool(steps)
        yield name, question, config, scores, steps, [r for r in log if "web_loss" in r], speeds


def report():
    lines = ["# Stage 4 trials", "",
             "Written by `kanaformer.train.trials`. Every model trained on the same graphics card (RTX 4060",
             "Laptop, 8 GB), but the card was held back during round 1 (t1): compare trials of one round",
             "with each other. Web loss is the average surprise per character at text from web sites never",
             "trained on (lower is better); the rest is the percent of first answers with every word right.", "",
             "| trial | what it asks | size | hours | card, TFLOP/s | examples seen | web loss | web pieces | dev | everyday | heldout |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, question, config, s, steps, _, speeds in rows():
        size = f"{config['parameters'] / 1e6:.1f}M" if config else ""
        hours = f"{config['settings']['hours']:g}" if config else ""
        card = "–".join(f"{x}" for x in sorted({round(min(speeds)), round(max(speeds))})) if speeds else ""
        seen = f"{steps[-1]['examples'] / 1e6:.1f}M" if steps else ""
        cells = [f"{s[k]:.3f}" if k == "web_loss" else f"{s[k]:.1f}" if k in s else ""
                 for k in ("web_loss", "web", "dev2", "everyday2", "heldout2")] if s else ["", "", "", "", ""]
        lines.append(f"| {name} | {question} | {size} | {hours} | {card} | {seen} | " + " | ".join(cells) + " |")
    (RESULTS / "trials.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def progress():
    state = subprocess.run(["systemctl", "--user", "is-active", "kanaformer-train"], capture_output=True, text=True)
    print("running" if state.stdout.strip() == "active" else "not running (make trials starts or continues)")
    for name, question, config, scores, steps, measured, speeds in rows():
        if scores:
            status = "done     " + json.dumps(scores)
        elif steps:
            hours = config["settings"]["hours"]
            status = (f"{steps[-1]['hours'] / hours:4.0%}     loss {steps[-1]['loss']}, "
                      f"{steps[-1]['examples_per_second']} examples/s"
                      + (f", card {speeds[-1]} TFLOP/s" + (" (held back!)" if speeds[-1] < SLOW else ""))
                      + (f", last measured {measured[-1]}" if measured else ""))
        else:
            status = "waiting"
        print(f"{name:18} {status}")


def main() -> int:
    if sys.argv[1:] == ["progress"]:
        progress()
        return 0
    failed = []
    for name, (_, settings) in TRIALS.items():
        folder = cache("runs", name)
        if (folder / "scores.json").exists():
            continue
        print(f"{time.strftime('%H:%M:%S')} {name}", flush=True)
        with open(cache("logs") / f"{name}.log", "a", encoding="utf-8") as out:
            code = subprocess.run([sys.executable, "-u", "-m", "kanaformer.train.run", name, json.dumps(settings)],
                                  stdout=out, stderr=subprocess.STDOUT).returncode
        report()
        if code:
            failed.append(name)  # go on with the others; the log says why
            print(f"{time.strftime('%H:%M:%S')} {name} failed, see its log", flush=True)
        elif not (folder / "scores.json").exists():
            print(f"{name} was stopped; run this again to continue")
            return 0
    print(f"{time.strftime('%H:%M:%S')} all trials done" + (f", failed: {failed}" if failed else ""), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
