"""Run one implementation over one test set: one process, the model loaded once, every file of the set in order.

usage: run.py <engine> <set> [tag]
engine: ours | nano | mlxaudio | tcpp | crisp | antirez | rs      set: ted | zh | lsc | lso
(nano: this engine with --nano's weights)
Writes results/<engine>-<set>-<tag>.json: wall time, peak memory footprint, each file's text (score.py scores them).
"""
import json, os, re, subprocess, sys, time, wave

D = os.path.dirname(os.path.abspath(__file__))
engine, name = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else "1"
lang = {"ted": "en", "zh": "zh", "lsc": "en", "lso": "en"}[name]
# paths relative to this folder (the processes run here): thousands of absolute paths can pass the argument limit
files = sorted(os.path.join("sets", name, f) for f in os.listdir(os.path.join(D, "sets", name)) if f.endswith(".wav"))
ENV = dict(os.environ, HF_HUB_OFFLINE="1")  # no engine pays for a Hub check (mlx-audio's load() makes one)
PY, E, M = os.path.join(D, ".venv", "bin", "python"), os.path.join(D, "engines"), os.path.join(D, "models")
BF16, Q8 = os.path.join(M, "cohere-transcribe-2.0"), os.path.join(M, "cohere-transcribe-2.0-8bit")
NANO = os.path.join(M, "cohere-transcribe-2.0-nano-8bit")

MLXAUDIO = r'''
import json, sys
from mlx_audio.stt import load
m = load(sys.argv[2])
print(json.dumps({f: m.generate(f, language=sys.argv[1]).text for f in sys.argv[3:]}))
'''


def run(cmd):
    """Run under /usr/bin/time -l: stdout, wall seconds, peak memory footprint (GiB, Metal allocations included)."""
    t = time.perf_counter()
    p = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, cwd=D, env=ENV)
    wall = time.perf_counter() - t
    if p.returncode:
        sys.exit(f"{engine} failed ({p.returncode}): {p.stderr[-2000:]}")
    m = re.search(r"(\d+)\s+peak memory footprint", p.stderr)
    return p.stdout, wall, int(m.group(1)) / 2**30 if m else None


def jsonl(out, key):
    rows = (json.loads(l) for l in out.splitlines() if l.startswith("{"))
    return {j[key]: j["text"] for j in rows if key in j and isinstance(j.get("text"), str)}  # skips summary lines


if engine in ("ours", "nano"):
    out, wall, peak = run([PY, "-I", os.path.join(D, "..", "cohere_transcribe_mlx.py"), "--model", Q8 if engine == "ours" else NANO,
                           "--language", lang, "--", *files])
    texts, cur = {}, None
    for line in out.splitlines():
        if line.startswith("== "):
            cur = line[3:]
        elif cur:
            texts[cur], cur = line, None
elif engine == "mlxaudio":
    out, wall, peak = run([PY, "-I", "-c", MLXAUDIO, lang, Q8, *files])
    texts = json.loads(out.strip().splitlines()[-1])
elif engine == "tcpp":
    lst = os.path.join(D, "results", f"list-{name}.txt")
    os.makedirs(os.path.dirname(lst), exist_ok=True)
    open(lst, "w").write("\n".join(files) + "\n")
    out, wall, peak = run([f"{E}/transcribe.cpp/build/bin/transcribe-cli", "-m", f"{M}/cohere-transcribe-2.0-Q8_0.gguf",
                           "-l", lang, "--timestamps", "none", "-q", "--batch", lst, "--batch-jsonl"])
    texts = jsonl(out, "file")
elif engine == "crisp":  # writes <file>.txt next to each input
    for f in files:
        if os.path.exists(os.path.join(D, f[:-4] + ".txt")):
            os.remove(os.path.join(D, f[:-4] + ".txt"))
    out, wall, peak = run([f"{E}/CrispASR/build/bin/crispasr", "-m", f"{M}/cohere-transcribe-2-q8_0.gguf", "-l", lang,
                           "-np", "-nt", "-otxt", *sum((["-f", f] for f in files), [])])
    texts = {f: " ".join(open(os.path.join(D, f[:-4] + ".txt")).read().split())
             for f in files if os.path.exists(os.path.join(D, f[:-4] + ".txt"))}
elif engine == "antirez":
    out, wall, peak = run([f"{E}/cohere-asr.c/cohere_asr_metal", "-d", BF16, "--language", lang, "--json",
                           *sum((["-i", f] for f in files), [])])
    texts = jsonl(out, "file")
elif engine == "rs":  # one line per file, in order
    out, wall, peak = run([f"{E}/cohere_transcribe_rs/transcribe-macos-aarch64/transcribe", "-m", BF16, "-l", lang, *files])
    lines = [l for l in out.splitlines() if l.strip()]
    if len(lines) != len(files):
        sys.exit(f"rs: {len(lines)} lines for {len(files)} files")
    texts = dict(zip(files, lines))
else:
    sys.exit(f"unknown engine {engine}")

audio = 0.0
for f in files:
    with wave.open(os.path.join(D, f)) as w:
        audio += w.getnframes() / w.getframerate()
os.makedirs(os.path.join(D, "results"), exist_ok=True)
json.dump({"engine": engine, "set": name, "tag": tag, "wall": wall, "audio_s": audio, "x_realtime": audio / wall,
           "peak_gib": peak, "texts": {os.path.basename(k): v for k, v in texts.items()}},
          open(os.path.join(D, "results", f"{engine}-{name}-{tag}.json"), "w"), ensure_ascii=False, indent=0)
print(f"{engine} {name} [{tag}]: {wall:.1f} s for {audio / 60:.1f} min = {audio / wall:.0f}x real time, "
      f"peak {'-' if peak is None else f'{peak:.2f} GiB'}, {len(texts)}/{len(files)} texts")
if len({os.path.basename(k) for k in texts} & {os.path.basename(f) for f in files}) < len(files):
    sys.exit(f"{engine} {name}: no text for {len(files) - len(texts)} files")
