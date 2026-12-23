"""What stage 3 reads with: two UniDic dictionaries and Tatoeba's checked furigana.

- UniDic cwj 2023.02 (NINJAL; BSD, LGPL or GPL), the dictionary the readings come from;
- UniDic 3.1.0 (the copy the unidic Python package downloads), compared with it once;
- Tatoeba's transcriptions export (CC BY 2.0 FR): furigana its users checked by hand, the
  reference readings for choosing the dictionary and learning corrections.

The dictionaries are checked against the checksums of the copies used on 2026-12-17. The
Tatoeba export changes every week; a different checksum is reported, not refused, and the
numbers in manifests/reading_*.json are from the copy of 2026-12-17.

Usage:
    python -m kanaformer.data.stage3_downloads
"""

import hashlib
import sys
import tarfile
import urllib.request
import zipfile

from kanaformer.paths import cache

FILES = [
    ("unidic-cwj-202302", "https://clrd.ninjal.ac.jp/unidic_archive/2302/unidic-cwj-202302.zip",
     "601bc4b0af794d3c20c2089771b8771209390e1b35b0f20c85cf0a10c9a98c6d", True),
    ("unidic-3.1.0", "https://cotonoha-dic.s3-ap-northeast-1.amazonaws.com/unidic-3.1.0.zip",
     "638718c4c63625ab300de4c92c67925d54c0e9e3830009eaa992f29819d59c43", True),
    ("tatoeba", "https://downloads.tatoeba.org/exports/transcriptions.tar.bz2",
     "361521a4378d67d40265c48f3164150841aeb42c6c288ef036fa27fc731ad976", False),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    for name, url, digest, strict in FILES:
        path = cache("downloads", name) / url.rsplit("/", 1)[1]
        if not path.exists():
            print(f"downloading {url}", file=sys.stderr)
            urllib.request.urlretrieve(url, path.with_suffix(".part"))
            path.with_suffix(".part").rename(path)
        got = sha256(path)
        if got != digest:
            if strict:
                raise SystemExit(f"{path} has checksum {got}, expected {digest}")
            print(f"note: {path.name} differs from the copy of 2026-12-17 (Tatoeba exports weekly)",
                  file=sys.stderr)
    tools = cache("tools")
    if not (tools / "unidic-cwj-202302" / "sys.dic").exists():
        zipfile.ZipFile(cache("downloads", "unidic-cwj-202302") / "unidic-cwj-202302.zip").extractall(
            tools / "unidic-cwj-202302")
    if not (tools / "unidic-3.1.0" / "unidic" / "sys.dic").exists():
        zipfile.ZipFile(cache("downloads", "unidic-3.1.0") / "unidic-3.1.0.zip").extractall(tools / "unidic-3.1.0")
    if not (cache("raw", "tatoeba") / "transcriptions.csv").exists():
        with tarfile.open(cache("downloads", "tatoeba") / "transcriptions.tar.bz2") as tar:
            tar.extract("transcriptions.csv", cache("raw", "tatoeba"), filter="data")
    print("stage 3 downloads in place", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
