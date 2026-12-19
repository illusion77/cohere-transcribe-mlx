"""Score results/*.json: speed, memory, error rate, and a paired comparison of each engine with a BF16 reference.

English: WER after Whisper's English normaliser. Mandarin: CER on letters and digits after NFKC and lower case.
The paired comparison counts, file by file, the errors an engine makes minus those of cohere-asr.c (BF16 weights),
with a 95% bootstrap interval over files. Writes scores.json.
"""
import glob, json, os, random, sys, unicodedata
from collections import defaultdict
import jiwer
from whisper_normalizer.english import EnglishTextNormalizer

D = os.path.dirname(os.path.abspath(__file__))
refs = json.load(open(os.path.join(D, "sets", "refs.json")))
english = EnglishTextNormalizer()
REFERENCE = "antirez"


def norm(s, t):
    if s == "zh":
        return " ".join(c for c in unicodedata.normalize("NFKC", t).lower() if c.isalnum())
    return english(t)


def errors(s, ref, hyp):
    o = jiwer.process_words(norm(s, ref) or "<empty>", norm(s, hyp) or "<empty>")
    return o.substitutions + o.deletions + o.insertions, len(norm(s, ref).split())


runs = defaultdict(list)
for path in sorted(glob.glob(os.path.join(D, "results", "*-*-*.json"))):
    r = json.load(open(path))
    runs[(r["engine"], r["set"])].append(r)

scores, per_file = {}, {}
for (engine, s), rs in sorted(runs.items()):
    keys = sorted(k for k in refs if k.startswith(s + "/"))
    want = {os.path.basename(k) for k in keys}
    complete = [r for r in rs if set(r["texts"]) == want]  # a run with missing or extra files is left out
    if not complete:
        print(f"{engine} {s}: no complete run")
        continue
    texts = complete[0]["texts"]  # errors are scored on the first complete run
    errs = [errors(s, refs[k], texts[os.path.basename(k)]) for k in keys]
    per_file[(engine, s)] = ([e for e, _ in errs], [texts[os.path.basename(k)] for k in keys], keys)
    scores.setdefault(engine, {})[s] = {
        "speed": [round(r["x_realtime"], 1) for r in complete],
        "peak_gib": [round(r["peak_gib"], 2) for r in complete if r.get("peak_gib")],
        "error": round(100 * sum(e for e, _ in errs) / sum(n for _, n in errs), 3),
        "incomplete_runs": len(rs) - len(complete)}

for (engine, s), (errs, texts, keys) in per_file.items():
    ref = per_file.get((REFERENCE, s))
    if ref is None or engine == REFERENCE:
        continue
    d = [a - b for a, b in zip(errs, ref[0])]
    random.seed(0)
    boot = sorted(sum(d[random.randrange(len(d))] for _ in d) for _ in range(2000))
    worst = max(range(len(d)), key=lambda i: abs(d[i]))
    scores[engine][s]["vs_bf16"] = {"net_errors": sum(d), "ci95": [boot[50], boot[1949]],
                                    "files_better": sum(x < 0 for x in d), "files_worse": sum(x > 0 for x in d),
                                    "largest_file": [os.path.basename(keys[worst]), d[worst]] if d[worst] else None}

# this engine against mlx-audio (same weights): edits between the transcripts per 10,000 reference words (characters for zh)
for s in ("ted", "zh", "lsc", "lso"):
    if ("ours", s) in per_file and ("mlxaudio", s) in per_file:
        _, a, keys = per_file[("ours", s)]
        _, b, _ = per_file[("mlxaudio", s)]
        o = jiwer.process_words([norm(s, t) or "<empty>" for t in b], [norm(s, t) or "<empty>" for t in a])
        n = sum(len(norm(s, refs[k]).split()) for k in keys)
        scores["ours"][s]["vs_mlxaudio_per_10k"] = round(1e4 * (o.substitutions + o.deletions + o.insertions) / n, 1)

json.dump(scores, open(os.path.join(D, "scores.json"), "w"), indent=1)
print(f"{'engine':9s} {'set':4s} {'speed (x real time)':22s} {'peak GiB':10s} {'error':>7s}  vs BF16 (net errors, 95% CI)")
for engine, sets in scores.items():
    for s, v in sets.items():
        b = v.get("vs_bf16")
        vs = f"{b['net_errors']:+d} [{b['ci95'][0]:+d}, {b['ci95'][1]:+d}], largest {b['largest_file']}" if b else ""
        peak = f"{max(v['peak_gib']):.2f}" if v["peak_gib"] else "-"
        print(f"{engine:9s} {s:4s} {', '.join(map(str, v['speed'])):22s} {peak:10s} {v['error']:6.2f}%  {vs}"
              + (f"  ({v['incomplete_runs']} incomplete runs left out)" if v["incomplete_runs"] else "")
              + (f"  vs mlx-audio {v['vs_mlxaudio_per_10k']}/10k ref {'chars' if s == 'zh' else 'words'}"
                 if "vs_mlxaudio_per_10k" in v else ""))
if any((e, s) not in per_file for e, s in runs):
    sys.exit("some engine and set have no complete run")
