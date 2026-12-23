"""Train a model for a given number of hours.

    python -m kanaformer.train.run NAME '{"hours": 2, "model": {...}, "mix": {...}}'
    python -m kanaformer.train.run NAME            # continue a run that was stopped

A run lives in <cache>/runs/NAME: config.json, log.jsonl (one line every LOG_EVERY steps and
one per measurement), last.pt (everything needed to continue, saved every save_minutes and
when stopped) and model.pt (the finished model). Stop it with Ctrl-C or SIGTERM
(`systemctl --user stop`): it saves first, and the same command continues at the same batch.

The learning rate follows the training time used, not the steps, so "2 hours" means the same
amount of work for the graphics card whatever the model. Time spent measuring, saving or
stopped does not count. With finish_by, a run that could no longer train all its hours before
that time plans fewer, so its learning rate still comes down to the end in time (a laptop that
was off for days, say); the plan only ever shrinks, and the log notes each change.
"""

import argparse
import concurrent.futures
import dataclasses
import datetime
import json
import math
import multiprocessing
import os
import queue
import signal
import sys
import threading
import time

import numpy as np

# Batches differ in shape; without this the card's memory breaks up until nothing fits.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kanaformer import vocab  # noqa: E402
from kanaformer.model import Config, Kanaformer  # noqa: E402
from kanaformer.paths import cache  # noqa: E402
from kanaformer.train import data  # noqa: E402

LOG_EVERY = 50
# With a deadline: what the end needs (the last measuring and every exam), and the share of the
# time left that training gets (the rest goes to measuring and saving on the way).
FINAL_RESERVE = 3 * 3600
TRAINING_SHARE = 0.95


@dataclasses.dataclass
class Settings:
    hours: float = 2.0
    seed: int = 1
    batch_tokens: int = 24000
    accumulate: int = 1  # batches per step, for models too large to take a whole step at once
    optimizer: str = "adamw"  # or "muon": Muon for the matrices inside the layers, AdamW for the rest
    lr: float = 1e-3
    muon_lr: float = 1e-3
    weight_decay: float = 0.05
    warmup: float = 0.03  # share of the time
    final_lr: float = 0.03  # share of the highest rate left at the end
    measure_at: tuple = (0.25, 0.5, 0.75)  # shares of the time; the end is always measured
    save_minutes: float = 20
    examine: bool = True  # convert the exams at the end, not only the web loss
    compile: bool = True
    model: dict = dataclasses.field(default_factory=dict)
    mix: dict = dataclasses.field(default_factory=dict)
    finish_at: float = 1.0  # from this share of the time on, the examples follow finish_mix
    finish_mix: dict = dataclasses.field(default_factory=dict)  # what changes from mix
    finish_by: str = ""  # local time, as 2027-01-21T18:00: plan fewer hours if they would end later


def _leave_stopping_to_the_trainer():
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, signal.SIG_IGN)


def same_settings(a, b):
    """Whether two sets of settings mean the same, defaults filled in. Through JSON, because a
    saved run has lists where the defaults have tuples."""
    a, b = (json.dumps(dataclasses.asdict(Settings(**x)), sort_keys=True) for x in (a, b))
    return a == b


def mix_of(s: Settings, finishing):
    return {**s.mix, **s.finish_mix} if finishing else s.mix


def planned(s: Settings, state, now):
    """Seconds of training for the whole run: s.hours, or what still fits before s.finish_by,
    never more than planned before."""
    total = min(s.hours * 3600, state.get("total") or math.inf)
    if s.finish_by:
        left = datetime.datetime.fromisoformat(s.finish_by).timestamp() - now - FINAL_RESERVE
        total = min(total, state["seconds"] + max(0.0, left) * TRAINING_SHARE)
    return max(total, state["seconds"])


def produce(seed, number, mix, batch_tokens, joined):
    """One chunk of examples and its batches (runs in a process of its own)."""
    examples = data.chunk(seed, number, data.Mix(**mix))
    return examples, data.batches(examples, seed, number, batch_tokens, joined)


class Feed:
    """Batches from (chunk, batch) on, made ahead of time."""

    def __init__(self, s: Settings, joined, chunk, batch, finishing=False):
        self.pool = concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"),
                                                           initializer=_leave_stopping_to_the_trainer)
        self.ready = queue.Queue(maxsize=8)
        self.stop = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self.work, args=(s, joined, chunk, batch, mix_of(s, finishing)),
                                       daemon=True)
        self.thread.start()

    def work(self, s, joined, chunk, batch, mix):
        try:
            make = data.collate_joined if joined else data.collate
            ask = lambda n: self.pool.submit(produce, s.seed, n, mix, s.batch_tokens, joined)  # noqa: E731
            coming = ask(chunk)
            while True:
                examples, batches = coming.result()
                coming = ask(chunk + 1)
                for b in range(batch, len(batches)):
                    tensors = [torch.from_numpy(a).pin_memory() for a in make([examples.pair(i) for i in batches[b]])]
                    item = (tensors, len(batches[b]), chunk, b + 1)
                    while not self.stop.is_set():
                        try:
                            self.ready.put(item, timeout=1)
                            break
                        except queue.Full:
                            pass
                    if self.stop.is_set():
                        return
                chunk, batch = chunk + 1, 0
        except BaseException as e:  # noqa: BLE001  shown by next()
            self.error = e

    def next(self):
        while True:
            try:
                return self.ready.get(timeout=5)
            except queue.Empty:
                if self.error:
                    raise RuntimeError("making the training examples failed") from self.error

    def close(self):
        self.stop.set()
        self.thread.join(timeout=30)
        self.pool.shutdown(cancel_futures=True)


def optimizers(model, s: Settings):
    inside = [p for n, p in model.named_parameters() if p.dim() == 2 and n.startswith(("encoder.", "decoder."))]
    tables = [p for n, p in model.named_parameters() if p.dim() == 2 and not n.startswith(("encoder.", "decoder."))]
    norms = [p for p in model.parameters() if p.dim() < 2]
    decay = {"weight_decay": s.weight_decay}
    plain = [{"params": tables, "weight_decay": 0.0}, {"params": norms, "weight_decay": 0.0}]
    if s.optimizer == "adamw":
        return [torch.optim.AdamW([{"params": inside, **decay}] + plain, lr=s.lr, betas=(0.9, 0.98), fused=True)]
    if s.optimizer == "muon":
        return [torch.optim.Muon(inside, lr=s.muon_lr, momentum=0.95, nesterov=True,
                                 adjust_lr_fn="match_rms_adamw", **decay),
                torch.optim.AdamW(plain, lr=s.lr, betas=(0.9, 0.98), fused=True)]
    raise SystemExit(f"unknown optimizer {s.optimizer}")


def rate(progress, s: Settings):
    if progress < s.warmup:
        return max(progress / s.warmup, 1e-3)
    x = min(1.0, (progress - s.warmup) / (1 - s.warmup))
    return s.final_lr + (1 - s.final_lr) * 0.5 * (1 + math.cos(math.pi * x))


def loss_of(model, compiled, batch):
    a, b, wanted = batch
    with torch.autocast("cuda", torch.bfloat16):
        hidden = compiled(a, b)
        keep = wanted != vocab.PAD
        scores = model.logits(hidden[keep])
    return F.cross_entropy(scores.float(), wanted[keep]), keep


def train(name, given):
    folder = cache("runs", name)
    config_path, last, final = folder / "config.json", folder / "last.pt", folder / "model.pt"
    if config_path.exists():
        saved = json.loads(config_path.read_text())
        if given is not None and not same_settings(given, saved["settings"]):
            raise SystemExit(f"{folder} holds a run with other settings; use another name")
        given = saved["settings"]
    elif given is None:
        raise SystemExit(f"no run called {name}; give its settings")
    s = Settings(**given)
    if final.exists():
        print(f"{name} is finished")
        return 0
    from kanaformer.train import card, measure

    tflops = round(card.speed(2)[0], 1)  # trials of equal hours are only fair at equal speed
    torch.cuda.empty_cache()
    torch.manual_seed(s.seed)
    torch.set_float32_matmul_precision("high")
    model = Kanaformer(Config(**s.model)).cuda()
    joined = model.config.kind == "prefix"
    opts = optimizers(model, s)
    state = dict(step=0, seconds=0.0, examples=0, tokens=0, chunk=0, batch=0, measured=0, finishing=False,
                 total=None)
    if last.exists():
        kept = torch.load(last, map_location="cuda", weights_only=True)
        model.load_state_dict(kept["model"])
        for o, k in zip(opts, kept["optimizers"]):
            o.load_state_dict(k)
        state = {**state, **kept["state"]}
        print(f"continuing {name} at step {state['step']:,}, {state['seconds'] / 3600:.2f} h of "
              f"{(state.get('total') or s.hours * 3600) / 3600:.1f}")
    config_path.write_text(json.dumps({"settings": dataclasses.asdict(s), "model": model.config.dict(),
                                       "parameters": model.parameters_count()}, indent=1) + "\n")
    compiled = torch.compile(model, dynamic=True) if s.compile else model
    log = open(folder / "log.jsonl", "a", encoding="utf-8")

    def note(**row):
        log.write(json.dumps({**row, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
        log.flush()
        print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)

    note(step=state["step"], card_tflops=tflops)

    def save():
        part = last.with_suffix(".part")
        torch.save({"model": model.state_dict(), "optimizers": [o.state_dict() for o in opts], "state": state}, part)
        part.rename(last)

    stopping = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopping.append(True))

    noted = [state["total"] or s.hours * 3600]

    def plan():
        total = planned(s, state, time.time())
        if abs(total - noted[0]) > 360:
            note(step=state["step"], planned_hours=round(total / 3600, 2))
            noted[0] = total
        state["total"] = total
        return total

    total = plan()
    feed = Feed(s, joined, state["chunk"], state["batch"], state["finishing"])
    recent, bad, since = [], 0, dict(seconds=state["seconds"], examples=state["examples"], tokens=state["tokens"])
    saved_at = time.time()
    batch = feed.next()
    for _ in range(2):  # compiling takes a minute and is not training: do it before the clock starts
        loss_of(model, compiled, [t.cuda() for t in batch[0]])[0].backward()
        model.zero_grad(set_to_none=True)
    clock = time.time()
    try:
        while state["seconds"] < total and not stopping:
            if not state["finishing"] and state["seconds"] >= s.finish_at * total:
                feed.close()
                state.update(finishing=True, chunk=state["chunk"] + 1, batch=0)
                feed = Feed(s, joined, state["chunk"], 0, True)
                batch = feed.next()
                note(step=state["step"], finishing=mix_of(s, True))
                clock = time.time()
            share = rate(state["seconds"] / total, s)
            for o in opts:
                for g in o.param_groups:
                    g.setdefault("top_lr", g["lr"])
                    g["lr"] = g["top_lr"] * share
            value = 0.0
            for _ in range(s.accumulate):
                tensors, n, chunk, position = batch
                loss, keep = loss_of(model, compiled, [t.cuda(non_blocking=True) for t in tensors])
                (loss / s.accumulate).backward()
                value += loss.detach() / s.accumulate
                state.update(examples=state["examples"] + n, chunk=chunk, batch=position,
                             tokens=state["tokens"] + int(keep.sum()))
                batch = feed.next()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            value = value.item()  # waits for the card, so the clock is honest
            if math.isfinite(value) and math.isfinite(norm.item()):
                for o in opts:
                    o.step()
                bad = 0
            else:
                bad += 1
                note(step=state["step"], skipped="loss or gradient is not a number")
                if bad >= 10:
                    raise SystemExit("10 bad steps in a row; stopping")
            for o in opts:
                o.zero_grad(set_to_none=True)
            recent.append(value)
            state["step"] += 1
            now = time.time()
            state["seconds"] += now - clock
            clock = now
            if state["step"] % LOG_EVERY == 0:
                spent = state["seconds"] - since["seconds"]
                note(step=state["step"], hours=round(state["seconds"] / 3600, 4), loss=round(float(np.mean(recent)), 4),
                     lr_share=round(share, 4), examples=state["examples"],
                     examples_per_second=round((state["examples"] - since["examples"]) / spent),
                     characters_per_second=round((state["tokens"] - since["tokens"]) / spent),
                     gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
                recent, since = [], {k: state[k] for k in since}
            due = state["measured"] < len(s.measure_at) and state["seconds"] >= s.measure_at[state["measured"]] * total
            if due:
                note(step=state["step"], hours=round(state["seconds"] / 3600, 4), **measure.quick(model, s.examine))
                state["measured"] += 1
            if due or time.time() - saved_at > s.save_minutes * 60:
                total = plan()
                save()
                saved_at = time.time()
            clock = time.time()
        if stopping:
            save()
            print(f"stopped and saved at step {state['step']:,}, {state['seconds'] / 3600:.2f} h of {total / 3600:.1f}")
            return 0
    finally:
        feed.close()
    model.eval()
    note(step=state["step"], hours=round(state["seconds"] / 3600, 4), **measure.quick(model, s.examine))
    part = final.with_suffix(".part")
    torch.save({"config": model.config.dict(), "model": model.state_dict(), "settings": dataclasses.asdict(s),
                "state": state}, part)
    part.rename(final)
    scores = measure.full(model, folder / "answers") if s.examine else {"web_loss": measure.quick(model, False)["web_loss"]}
    (folder / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps(scores))
    last.unlink(missing_ok=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("name")
    ap.add_argument("settings", nargs="?", help="JSON; leave out to continue a run")
    args = ap.parse_args()
    return train(args.name, json.loads(args.settings) if args.settings else None)


if __name__ == "__main__":
    sys.exit(main())
