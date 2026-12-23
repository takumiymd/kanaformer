"""Stage 5: the teacher, the design stage 4 chose, trained for four weeks of graphics card time.

    make teacher     start or continue, in the background (closing the terminal is fine)
    make pause       save and stop; `make teacher` continues at the same batch
    make progress    how far it is, its scores so far, and when it should end

The run must end before 2027-01-22: finish_by makes it plan fewer hours if it was stopped for
too long to train them all in time, so it still ends properly (run.py). Measured every 12 hours of training on the web text
and dev2; every exam once at the end.
"""

import datetime
import json
import subprocess
import sys

from kanaformer.paths import cache
from kanaformer.train.card import SLOW
from kanaformer.train.trials import TRIALS

NAME = "teacher"
HOURS = 4 * 7 * 24
EVERY = 12  # hours of training between measurements
# t2-large (112M) as it was tried, longer, and with the checked sentences (Tatoeba and Claude)
# as a small share until the last 5% of the time and a large one after (stage 4, round 3).
SETTINGS = {**TRIALS["t2-large"][1], "hours": HOURS,
            "measure_at": [round(EVERY * i / HOURS, 6) for i in range(1, HOURS // EVERY)],
            "mix": {"supervised_share": 0.02},
            "finish_at": 0.95, "finish_mix": {"supervised_share": 0.3},
            "finish_by": "2027-01-21T18:00"}


def log():
    path = cache("runs", NAME) / "log.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def progress():
    state = subprocess.run(["systemctl", "--user", "is-active", "kanaformer-train"], capture_output=True, text=True)
    print("running" if state.stdout.strip() == "active" else "not running (make teacher starts or continues)")
    rows = log()
    folder = cache("runs", NAME)
    if (folder / "scores.json").exists():
        print("finished:", (folder / "scores.json").read_text().strip())
        return
    steps = [r for r in rows if "examples" in r]
    if not steps:
        print("not started")
        return
    plan = ([r["planned_hours"] for r in rows if "planned_hours" in r] or [HOURS])[-1]
    last = steps[-1]
    speed = [r["card_tflops"] for r in rows if "card_tflops" in r][-1]
    print(f"{NAME}: {last['hours']:.1f} of {plan:g} hours ({last['hours'] / plan:.1%}), step {last['step']:,}, "
          f"loss {last['loss']}, {last['examples_per_second']} examples/s, {last['examples'] / 1e6:.0f}M examples, "
          f"card {speed} TFLOP/s" + (" (held back! see card.py)" if speed < SLOW else ""))
    if any("finishing" in r for r in rows):
        print("in the last stretch: more checked sentences")
    for r in [r for r in rows if "web_loss" in r][-6:]:
        print(f"  at {r['hours']:6.1f} h: web loss {r['web_loss']}" + (f", dev2 {r['dev2']}" if "dev2" in r else ""))
    # training hours per hour on the clock, since the run last started
    start = max(i for i, r in enumerate(rows) if "card_tflops" in r)
    timed = [r for r in rows[start:] if "examples" in r and "at" in r]
    if len(timed) > 1:
        wall = (datetime.datetime.fromisoformat(timed[-1]["at"]) - datetime.datetime.fromisoformat(timed[0]["at"]))
        ratio = (timed[-1]["hours"] - timed[0]["hours"]) / max(wall.total_seconds() / 3600, 1e-9)
        end = datetime.datetime.now() + datetime.timedelta(hours=(plan - last["hours"]) / max(ratio, 0.01) + 1)
        print(f"ends about {end:%Y-%m-%d %H:%M} if it keeps running (at the latest {SETTINGS['finish_by'].replace('T', ' ')})")


def main() -> int:
    if sys.argv[1:] == ["progress"]:
        progress()
        return 0
    with open(cache("logs") / f"{NAME}.log", "a", encoding="utf-8") as out:
        return subprocess.run([sys.executable, "-u", "-m", "kanaformer.train.run", NAME, json.dumps(SETTINGS)],
                              stdout=out, stderr=subprocess.STDOUT).returncode


if __name__ == "__main__":
    sys.exit(main())
