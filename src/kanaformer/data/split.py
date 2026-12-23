"""The held-out part of the training text: whole web sites kanaformer never trains on.

Stage 4 compares models by how well they convert text they have not seen. Pages of one site
are often near copies of each other (templates, boilerplate, reposts), so the split is by
site: a document is held out when its host hashes to 0 modulo HOST_MOD. Sites with more
than MAX_HOST_DOCS documents always stay in training; one of them (ameblo.jp has 39,000)
would otherwise decide the held-out text alone.

For each cleaned FineWeb-2 file this writes <cache>/split/fineweb2/<file>.heldout.npy, one
boolean per document in file order (the order of the reading files too), and the sizes to
manifests/split.json. The Tatoeba and Claude sentences are all for training: the exams
already hold out Tatoeba sentences and everyday messages.

Usage:
    python -m kanaformer.data.split
"""

import collections
import json
import sys
import zlib

import numpy as np
import pyarrow.parquet as pq

from kanaformer.paths import MANIFESTS, cache

HOST_MOD = 500
MAX_HOST_DOCS = 1000


def held_out_hosts(src):
    counts = collections.Counter()
    for p in sorted(src.glob("*.parquet")):
        counts.update(pq.read_table(p, columns=["host"]).column(0).to_pylist())
    return {h for h, n in counts.items() if n <= MAX_HOST_DOCS and zlib.crc32(h.encode()) % HOST_MOD == 0}, counts


def main() -> int:
    src = cache("clean", "fineweb2")
    dst = cache("split", "fineweb2")
    hosts, counts = held_out_hosts(src)
    docs = held = 0
    for p in sorted(src.glob("*.parquet")):
        mask = np.array([h in hosts for h in pq.read_table(p, columns=["host"]).column(0).to_pylist()], dtype=bool)
        np.save(dst / f"{p.stem}.heldout.npy", mask)
        docs += len(mask)
        held += int(mask.sum())
    summary = {"rule": f"crc32(host) % {HOST_MOD} == 0, hosts with at most {MAX_HOST_DOCS} documents",
               "documents": docs, "hosts": len(counts), "held_out_documents": held,
               "held_out_hosts": len(hosts), "held_out_share": round(held / docs, 5)}
    (MANIFESTS / "split.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
