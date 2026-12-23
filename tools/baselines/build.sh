#!/usr/bin/env bash
# Rebuilds the converters kanaformer is measured against, at the commits and model revisions
# the 2026-12-17 baselines used, into <cache>/baselines. Steps that are already done are
# skipped, so this is also a check that the cache is complete.
#
# Needs: git, cargo (Rust), swift (for Zenzai), cmake and ninja (for llama.cpp), and the
# kanaformer venv (for downloading models). Takes about an hour on a laptop.
set -euo pipefail

B="${KANAFORMER_HOME:-$HOME/.cache/kanaformer}/baselines"
PY="${KANAFORMER_HOME:-$HOME/.cache/kanaformer}/venv/bin/python"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$B"

# Clone a repository at an exact commit (fetching only that commit), with its submodules.
checkout() {
    local url=$1 commit=$2 dir=$3
    if [ -d "$dir/.git" ]; then
        local have; have=$(git -C "$dir" rev-parse HEAD)
        [ "$have" = "$commit" ] || { echo "$dir is at $have, expected $commit" >&2; exit 1; }
        echo "ok      $dir at ${commit:0:8}"
        return
    fi
    git init -q "$dir"
    git -C "$dir" remote add origin "$url"
    git -C "$dir" fetch -q --depth 1 origin "$commit"
    git -C "$dir" checkout -q FETCH_HEAD
    git -C "$dir" submodule update -q --init --recursive --depth 1
    echo "cloned  $dir at ${commit:0:8}"
}

# Download a Hugging Face model at an exact revision.
model() {
    local repo=$1 revision=$2 dir=$3; shift 3
    if [ -e "$dir/.done" ]; then echo "ok      $dir"; return; fi
    "$PY" -I -c "
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3],
                  allow_patterns=sys.argv[4:] or None)
" "$repo" "$revision" "$dir" "$@"
    touch "$dir/.done"
    echo "fetched $dir"
}

# mitsume-v1 (Apache-2.0), plus kanaformer's answer printer.
checkout https://github.com/sizumita/mitsume-engine.git 2eb502377e1b4fcb04fdd3fa20f801dca2b86772 "$B/mitsume/src"
cp "$HERE/kanaformer-dump.rs" "$B/mitsume/src/crates/mitsume-ggml/src/bin/kanaformer-dump.rs"
if [ ! -x "$B/mitsume/src/target/release/kanaformer-dump" ]; then
    (cd "$B/mitsume/src" && cargo build --release -p mitsume-ggml --bin kanaformer-dump)
fi
model sizumita/mitsume-v1-medium 45bda2ec1a10bc71b407940744a03b692f7b5fe8 "$B/mitsume/models/mitsume-v1-medium"
model sizumita/mitsume-v1-xsmall 0d62a5dab70cd19c4de5fb124f9f135506baa6ab "$B/mitsume/models/mitsume-v1-xsmall"

# karukan (MIT OR Apache-2.0). Its benchmark tool downloads jinen-v2-small itself, into
# <cache>/baselines/hf, the first time it runs (revision 3461d057 on 2026-12-17).
checkout https://github.com/togatoga/karukan.git 9e98d966d2481d2aefe9910416ce78778462fca6 "$B/karukan/src"
if [ ! -x "$B/karukan/src/target/release/ajimee-bench" ]; then
    (cd "$B/karukan/src" && cargo build --release -p karukan-cli --bin ajimee-bench)
fi

# Zenzai: azooKey's converter (MIT) on llama.cpp b4846 from azooKey's fork, which adds the
# zenz tokenizer; the model is CC BY-SA 4.0.
checkout https://github.com/azooKey/AzooKeyKanaKanjiConverter.git 6da817432df43103904332a237a424a1ff015d14 "$B/zenzai/src"
checkout https://github.com/fkunn1326/llama.cpp.git 10131b23ee0dbd9d03dfc618cec9fe3402919277 "$B/zenzai/llama.cpp"
L="$B/zenzai/llama.cpp/build/bin"
if [ ! -e "$L/libllama.so" ]; then
    (cd "$B/zenzai/llama.cpp" &&
     cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF \
           -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF &&
     cmake --build build -j "$(nproc)")
fi
BIN=$(cd "$B/zenzai/src" && swift build -c release --show-bin-path)
if [ ! -x "$BIN/CliTool" ]; then
    (cd "$B/zenzai/src" && swift build -c release --traits ZenzaiCPU -Xlinker "-L$L" -Xlinker -rpath -Xlinker "$L" \
                                       -Xlinker -lggml -Xlinker -lggml-base)
fi
model Miwa-Keita/zenz-v3.2-small-gguf ef3e66e3665fe6a19598e6578e9b88a994b647fd "$B/zenzai/models/zenz-v3.2-small" ggml-model-Q5_K_M.gguf

echo "all converters are in $B"
