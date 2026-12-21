#!/bin/sh
# Every run behind the README (after setup.sh), then scores.json and latency.json. Stops at the first failure.
#   sh reproduce.sh
set -eu
cd "$(dirname "$0")"
if [ -d results ] && [ -n "$(ls results 2>/dev/null)" ]; then
  echo "results/ is not empty: move it away first, so old runs do not mix in" >&2
  exit 1
fi
for tag in 1 2; do
  for s in ted zh lsc; do
    for e in ours nano mlxaudio tcpp crisp antirez rs; do .venv/bin/python run.py $e $s $tag; done
  done
done
for e in ours nano mlxaudio tcpp crisp antirez rs; do .venv/bin/python run.py $e lso 1; done
.venv/bin/python score.py
.venv/bin/python latency.py
