"""End-to-end time for one 20 s clip (sets/latency.wav, the first 20 s of a TED talk): a new process each time,
model load included, no Hub check (HF_HUB_OFFLINE=1). One warm-up run, then the median of three. Writes latency.json."""
import json, os, statistics, subprocess, time

D = os.path.dirname(os.path.abspath(__file__))
F, E, M = os.path.join(D, "sets", "latency.wav"), os.path.join(D, "engines"), os.path.join(D, "models")
PY, BF16, Q8 = (os.path.join(D, ".venv", "bin", "python"), os.path.join(M, "cohere-transcribe-2.0"),
                os.path.join(M, "cohere-transcribe-2.0-8bit"))
CMDS = {
    "ours": [PY, "-I", os.path.join(D, "..", "cohere_transcribe_mlx.py"), "--model", Q8, "--language", "en", F],
    "nano": [PY, "-I", os.path.join(D, "..", "cohere_transcribe_mlx.py"), "--model", os.path.join(M, "cohere-transcribe-2.0-nano-8bit"),
             "--language", "en", F],
    "tcpp": [f"{E}/transcribe.cpp/build/bin/transcribe-cli", "-m", f"{M}/cohere-transcribe-2.0-Q8_0.gguf", "-l", "en",
             "--timestamps", "none", "-q", F],
    "crisp": [f"{E}/CrispASR/build/bin/crispasr", "-m", f"{M}/cohere-transcribe-2-q8_0.gguf", "-l", "en", "-np", "-nt", "-f", F],
    "rs": [f"{E}/cohere_transcribe_rs/transcribe-macos-aarch64/transcribe", "-m", BF16, "-l", "en", F],
    "antirez": [f"{E}/cohere-asr.c/cohere_asr_metal", "-d", BF16, "--language", "en", "--silent", "-i", F],
    "mlxaudio": [PY, "-I", "-c", "import sys; from mlx_audio.stt import load; "
                 "print(load(sys.argv[1]).generate(sys.argv[2], language='en').text)", Q8, F],
}
import sys
out = json.load(open(os.path.join(D, "latency.json"))) if len(sys.argv) > 1 and os.path.exists(os.path.join(D, "latency.json")) else {}
for name, cmd in CMDS.items():
    if len(sys.argv) > 1 and name not in sys.argv[1:]:  # (latency.py nano: only those, the rest kept)
        continue
    times = []
    for _ in range(4):
        t = time.perf_counter()
        subprocess.run(cmd, capture_output=True, check=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))
        times.append(time.perf_counter() - t)
    out[name] = round(statistics.median(times[1:]), 3)
    print(f"{name:9s} {out[name]:.2f} s  (runs: {', '.join(f'{x:.2f}' for x in times)})", flush=True)
json.dump(out, open(os.path.join(D, "latency.json"), "w"), indent=1)
