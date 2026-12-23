"""Download a sample of FineWeb-2's Japanese web text.

FineWeb-2 (HuggingFaceFW/fineweb-2, ODC-By 1.0, made from Common Crawl) has about 716 GB of
Japanese in 175 Parquet files. Each file is made of row groups of 1,000 documents, and each
row group comes from one or two crawls between 2013 and 2024. This takes evenly spaced runs
of row groups from every file, so the sample covers every crawl, and writes them to
`<cache>/raw/fineweb2/` with only the columns kanaformer uses.

It can be stopped and started again: finished files are skipped. What was taken (the
dataset's revision and the row groups of every file) is written to
`manifests/fineweb2.json`, so the same sample can be downloaded again later.

Usage:
    python -m kanaformer.data.fineweb2 --gb 15
"""

import argparse
import concurrent.futures
import json
import random
import shutil
import sys
import threading
import time
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from kanaformer.paths import MANIFESTS, cache

REPO_ID = "HuggingFaceFW/fineweb-2"
LANG = "jpn_Jpan"
COLUMNS = ["text", "id", "dump", "url", "date", "minhash_cluster_size", "language_score"]
RUN = 10  # row groups read in one go: about 17 MB, so few requests reach Hugging Face
BLOCK = 32 << 20

print_lock = threading.Lock()


def log(msg):
    with print_lock:
        print(time.strftime("%H:%M:%S"), msg, flush=True)


def remote(rev, name):
    return f"datasets/{REPO_ID}@{rev}/data/{LANG}/train/{name}.parquet"


def retry(what, fn, attempts=8):
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # network errors, 429s, timeouts
            if i == attempts - 1:
                raise
            wait = min(300, 10 * 2**i)
            log(f"{what}: {type(e).__name__}: {e}; retrying in {wait} s")
            time.sleep(wait)


def make_plan(fs, rev, files, gb, seed):
    """Row groups to take from each file: evenly spaced runs, about `gb` GB in all."""
    total = sum(f["size"] for f in files)
    share = min(1.0, gb * 1e9 / total)
    rng = random.Random(seed)

    def groups_in(f):
        def read():
            with fs.open(remote(rev, f["name"]), "rb", block_size=1 << 20) as fh:
                return pq.ParquetFile(fh).metadata.num_row_groups
        return retry(f"footer {f['name']}", read)

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        counts = list(pool.map(groups_in, files))

    plan = []
    for f, n in zip(files, counts):
        runs = max(1, round(n * share / RUN))
        slot = n / runs
        groups = set()
        for i in range(runs):
            start = int(i * slot + rng.random() * max(0.0, slot - RUN))
            groups.update(range(start, min(n, start + RUN)))
        plan.append({"name": f["name"], "size": f["size"], "sha256": f["sha256"],
                     "row_groups_in_file": n, "row_groups": sorted(groups)})
    return plan


def runs_of(groups):
    run = [groups[0]]
    for g in groups[1:]:
        if g == run[-1] + 1 and len(run) < RUN:
            run.append(g)
        else:
            yield run
            run = [g]
    yield run


def fetch(fs, rev, entry, out_dir):
    dst = out_dir / f"{entry['name']}.parquet"
    if dst.exists():
        return entry["name"], None
    tmp = out_dir / f"{entry['name']}.parquet.part"
    state = {}

    def open_file():
        state["fh"] = fs.open(remote(rev, entry["name"]), "rb", block_size=BLOCK)
        state["pf"] = pq.ParquetFile(state["fh"])

    retry(f"open {entry['name']}", open_file)
    writer, rows = None, 0
    try:
        for run in runs_of(entry["row_groups"]):
            def read():
                try:
                    return state["pf"].read_row_groups(run, columns=COLUMNS)
                except Exception:
                    state["fh"].close()
                    open_file()
                    raise
            table = retry(f"{entry['name']} row groups {run[0]}-{run[-1]}", read)
            if writer is None:
                writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
            writer.write_table(table)
            rows += table.num_rows
    finally:
        state["fh"].close()
        if writer is not None:
            writer.close()
    tmp.rename(dst)
    return entry["name"], {"rows": rows, "bytes": dst.stat().st_size}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gb", type=float, default=15, help="about this many GB of the source files")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--manifest", default=str(MANIFESTS / "fineweb2.json"))
    ap.add_argument("--limit-files", type=int, help="only the first N files (for a quick test)")
    args = ap.parse_args()

    out_dir = cache("raw", "fineweb2")
    manifest_path = Path(args.manifest)
    fs = HfFileSystem()

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        rev = manifest["revision"]
        log(f"using the existing plan in {manifest_path} (revision {rev[:12]})")
    else:
        info = HfApi().dataset_info(REPO_ID)
        rev = info.sha
        tree = HfApi().list_repo_tree(REPO_ID, repo_type="dataset", revision=rev,
                                      path_in_repo=f"data/{LANG}/train")
        files = sorted(({"name": t.path.rsplit("/", 1)[1].removesuffix(".parquet"), "size": t.size,
                         "sha256": t.lfs.sha256 if t.lfs else None} for t in tree
                        if t.path.endswith(".parquet")), key=lambda f: f["name"])
        log(f"{len(files)} files, {sum(f['size'] for f in files) / 1e9:.1f} GB at revision {rev[:12]}; planning")
        gb = args.gb
        if args.limit_files:
            gb *= sum(f["size"] for f in files[:args.limit_files]) / sum(f["size"] for f in files)
            files = files[:args.limit_files]
        manifest = {
            "dataset": REPO_ID, "language": LANG, "revision": rev, "license": "ODC-By 1.0",
            "columns": COLUMNS, "seed": args.seed, "target_gb": args.gb,
            "files": make_plan(fs, rev, files, gb, args.seed),
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")

    entries = manifest["files"]
    groups = sum(len(e["row_groups"]) for e in entries)
    need = groups * 1.8e6
    free = shutil.disk_usage(out_dir).free
    if free < need * 1.5:
        log(f"not enough disk space: {free / 1e9:.0f} GB free, about {need / 1e9:.0f} GB needed")
        return 1
    log(f"taking {groups:,} row groups (about {groups * 1000:,} documents, {need / 1e9:.1f} GB) "
        f"from {len(entries)} files into {out_dir}")

    done = rows = size = 0
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(fetch, fs, rev, e, out_dir) for e in entries]
        for fut in concurrent.futures.as_completed(futures):
            name, stats = fut.result()
            done += 1
            if stats:
                rows += stats["rows"]
                size += stats["bytes"]
                rate = size / max(1.0, time.time() - start)
                log(f"{done}/{len(entries)} {name}: {stats['rows']:,} documents, "
                    f"{stats['bytes'] / 1e6:.0f} MB (this run: {size / 1e9:.2f} GB, {rate / 1e6:.1f} MB/s)")
    log(f"finished: {len(entries)} files in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
