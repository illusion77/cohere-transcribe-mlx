#!/bin/sh
# Fetch the test data, the weights and the other implementations at the versions benchmarked, build them, and
# build the test sets. Needs the Xcode command line tools, git, cmake, ffmpeg and uv. Run from this folder:
#   sh setup.sh
# Everything lands in this folder (~28 GB).
set -e
cd "$(dirname "$0")"
uv venv -q --python 3.13 .venv
uv pip install -q --python .venv/bin/python -r requirements.txt
PY=.venv/bin/python

$PY - <<'PY'
from huggingface_hub import hf_hub_download, snapshot_download
get = lambda repo, rev, f, typ, d: hf_hub_download(repo, f, revision=rev, repo_type=typ, local_dir=d)
get("distil-whisper/tedlium-long-form", "ea3a78479fb5337761f359abcd4e883d2d6e3c5b",
    "data/test-00000-of-00001-7a1bb92f62e929b8.parquet", "dataset", "data")
for f in ("data/cmn_hans_cn/test.tsv", "data/cmn_hans_cn/audio/test.tar.gz"):
    get("google/fleurs", "70bb2e84b976b7e960aa89f1c648e09c59f894dd", f, "dataset", "data")
get("handy-computer/cohere-transcribe-2.0-gguf", "c5ee570b152bafdede71a08da15a10526d889209",
    "cohere-transcribe-2.0-Q8_0.gguf", "model", "models")
get("cstr/cohere-transcribe-2.0-GGUF", "22225efed010d41d55c7b6e188111088fab07be4",
    "cohere-transcribe-2-q8_0.gguf", "model", "models")
snapshot_download("CohereLabs/cohere-transcribe-2.0", revision="e7a14c47621a0b2f905fe22e42f601ac0e218201",
                  local_dir="models/cohere-transcribe-2.0")
snapshot_download("mlx-community/cohere-transcribe-2.0-8bit", revision="062c60e1cbad7fdb2591235b569fb8ba6b709f8b",
                  local_dir="models/cohere-transcribe-2.0-8bit")
snapshot_download("mlx-community/cohere-transcribe-2.0-nano-8bit", revision="a672c2ff33b580749bd81473b4526a1a0b021e9f",
                  local_dir="models/cohere-transcribe-2.0-nano-8bit")
PY
for split in test-clean test-other; do
  [ -d data/LibriSpeech/$split ] || curl -sSfL https://www.openslr.org/resources/12/$split.tar.gz | tar xz -C data
done

mkdir -p engines && cd engines
clone() { [ -d "$2" ] || git clone -q "https://github.com/$1" "$2"; git -C "$2" -c advice.detachedHead=false checkout -q "$3"; }
clone handy-computer/transcribe.cpp transcribe.cpp fcdf11c
clone CrispStrobe/CrispASR CrispASR 1c8cfaa
clone antirez/cohere-asr.c cohere-asr.c 41d2e04
git -C CrispASR submodule update --init -q
for d in transcribe.cpp CrispASR; do cmake -S $d -B $d/build -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build $d/build -j >/dev/null; done
make -C cohere-asr.c metal >/dev/null
[ -d cohere_transcribe_rs ] || { curl -sSfLo rs.zip https://github.com/second-state/cohere_transcribe_rs/releases/download/v2.0.0/transcribe-macos-aarch64.zip && unzip -q rs.zip -d cohere_transcribe_rs && rm rs.zip; }
cd .. && $PY prep.py
