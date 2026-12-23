"""kanaformer's command line.

    kanaformer exams                    list the exams and check they are unchanged
    kanaformer baseline NAME [EXAM...]  run a converter on the exams and score it
    kanaformer report                   write results/README.md from every result so far
"""

import argparse
import datetime
import json
import sys
import time

from kanaformer import exams, paths, score
from kanaformer.paths import RESULTS, cache


def cmd_exams(_args):
    exams.verify()
    for name in exams.ALL:
        kind = "milestone" if name in exams.MILESTONE else "JIME only" if name == "anchors" else "development"
        print(f"{name:9} {len(exams.load(name)):5} cases  {kind}")
    print("all exams match exams/SHA256SUMS")


def cmd_baseline(args):
    from kanaformer import converters
    exams.verify()
    conv = converters.get(args.name)
    chosen = args.exams or [e for e in exams.ALL if e != "anchors" or args.name.startswith("jime")]
    out_dir = cache("results", args.name)
    result_path = RESULTS / f"{args.name}.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {"exams": {}}
    about = {k: paths.shown(v) if isinstance(v, str) else v for k, v in conv.describe().items()}
    result.update(converter=args.name, uses_context=conv.uses_context, **about)
    for name in chosen:
        cases = exams.load(name)
        start = time.time()
        actuals = conv.convert(cases)
        seconds = time.time() - start
        verdicts = [score.judge(c, a) for c, a in zip(cases, actuals)]
        summary = score.summarize(cases, actuals, verdicts)
        summary.update(seconds=round(seconds, 1), date=datetime.date.today().isoformat())
        result["exams"][name] = summary
        with open(out_dir / f"{name}.tsv", "w", encoding="utf-8") as f:
            f.write("# id\treading\tcontext\taccepted\tactual\tverdict\n")
            for c, a, v in zip(cases, actuals, verdicts):
                f.write(f"{c.id}\t{c.reading}\t{c.context}\t{' | '.join(c.answers)}\t{a}\t{v}\n")
        shown = (f"{summary['passed']}/{summary['cases']}" if "passed" in summary else
                 f"{100 * summary['score']:.1f}% every word right, {100 * summary['exact_rate']:.1f}% exact")
        print(f"{args.name:20} {name:9} {shown}  ({seconds:.0f} s)", flush=True)
        RESULTS.mkdir(exist_ok=True)
        result_path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")


def cmd_report(_args):
    rows = [json.loads(p.read_text()) for p in RESULTS.glob("*.json")]
    cols = [("dev2", "dev"), ("everyday2", "everyday"), ("heldout2", "heldout"), ("test2", "test"),
            ("mozc", "Mozc's checks"), ("ajimee", "AJIMEE exact (every word right)")]
    first = [("dev", "dev"), ("everyday", "everyday"), ("heldout", "heldout"), ("test", "test")]

    def cell(r, e):
        s = r["exams"].get(e)
        if not s:
            return ""
        if "passed" in s:
            return f"{s['passed']}/{s['cases']}"
        if e == "ajimee":
            return f"{100 * s['exact_rate']:.1f} ({100 * s['score']:.1f})"
        return f"{100 * s['score']:.1f}"

    def ajimee(r):
        s = r["exams"].get("ajimee")
        return -s["exact_rate"] if s else 0

    def about(r):
        what = r.get("about") or r.get("model") or r.get("package") or r.get("binary", "")
        if r.get("engine_commit"):
            what += f", engine {r['engine_commit'][:8]}"
        return what

    rows.sort(key=lambda r: (ajimee(r), r["converter"]))
    lines = [
        "# Baselines",
        "",
        "Written by `kanaformer report`; every number comes from `kanaformer baseline NAME`, and",
        "every answer is kept in the cache folder (`results/NAME/EXAM.tsv`).",
        "",
        "Percent of sentences with every word right (spelling variants allowed), the number of",
        "Mozc's checks passed, and AJIMEE-Bench's own exact-match Acc@1 with every word right in",
        "brackets. dev, everyday, heldout and test are the second versions (dev2 and so on), with",
        "readings as people type them; the first versions are in the table after. The exams are",
        "described in [exams/README.md](../exams/README.md).",
        "",
        "| converter | " + " | ".join(h for _, h in cols) + " | reads context |",
        "|---|" + "---:|" * len(cols) + "---|",
    ]
    for r in rows:
        lines.append(f"| {r['converter']} | " + " | ".join(cell(r, e) for e, _ in cols)
                     + f" | {'yes' if r.get('uses_context') else 'no'} |")
    lines += ["", "The first versions, whose readings came from MeCab alone (私 read わたくし and so on):", "",
              "| converter | " + " | ".join(h for _, h in first) + " |", "|---|" + "---:|" * len(first)]
    for r in rows:
        lines.append(f"| {r['converter']} | " + " | ".join(cell(r, e) for e, _ in first) + " |")
    lines += ["", "| converter | what was measured | settings |", "|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['converter']} | {about(r)} | {r.get('settings', '')} |")
    notes = RESULTS / "notes.md"
    if notes.exists():
        lines += ["", notes.read_text().strip()]
    lines.append("")
    (RESULTS / "README.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(prog="kanaformer", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("exams").set_defaults(fn=cmd_exams)
    b = sub.add_parser("baseline")
    b.add_argument("name")
    b.add_argument("exams", nargs="*")
    b.set_defaults(fn=cmd_baseline)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    args = ap.parse_args()
    args.fn(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
