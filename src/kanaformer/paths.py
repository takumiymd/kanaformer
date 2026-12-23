"""Where kanaformer keeps things.

Code and small text files are in the repository. Everything big (downloaded text,
training files, checkpoints, other converters' builds) is in the cache folder,
`~/.cache/kanaformer`, or `$KANAFORMER_HOME` when that is set. JIME is a checkout next to this
repository (`../jime`), or `$KANAFORMER_JIME`.
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXAMS = REPO / "exams"
RESULTS = REPO / "results"
MANIFESTS = REPO / "manifests"


def home() -> Path:
    """The cache folder, created on first use."""
    p = Path(os.environ.get("KANAFORMER_HOME") or Path.home() / ".cache" / "kanaformer")
    p.mkdir(parents=True, exist_ok=True)
    return p


def jime() -> Path:
    """The JIME checkout."""
    return Path(os.environ.get("KANAFORMER_JIME") or REPO.parent / "jime")


def shown(path) -> str:
    """A path as written in results and manifests: the JIME checkout as <jime>, home as ~."""
    return str(path).replace(str(jime()), "<jime>").replace(str(Path.home()), "~")


def cache(*parts: str) -> Path:
    """A folder inside the cache folder, created on first use."""
    p = home().joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
