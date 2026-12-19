"""Build the test sets in sets/ from data/ (see setup.sh), 16 kHz mono 16-bit WAV, references in sets/refs.json.

ted      TED-LIUM long-form test: 11 whole talks, 2.5 h
zh       FLEURS cmn_hans_cn test utterances in TSV order, 0.3 s apart, cut into a new file each time one passes
         300 s; the first 12 files, 1.0 h
lsc/lso  LibriSpeech test-clean / test-other: 2,620 / 2,939 utterances, 5.4 / 5.3 h
latency.wav  the first 20 s of the first TED talk
"""
import csv, glob, io, json, os, subprocess, tarfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pyarrow.parquet as pq, soundfile as sf

D = os.path.dirname(os.path.abspath(__file__))
SETS, DATA = os.path.join(D, "sets"), os.path.join(D, "data")
refs = {}

os.makedirs(f"{SETS}/ted", exist_ok=True)
talks = pq.read_table(glob.glob(f"{DATA}/data/test-*.parquet")[0]).to_pylist()
for r in talks:
    x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
    assert sr == 16000
    name = f"ted/{r['speaker_id']}.wav"
    sf.write(f"{SETS}/{name}", x.mean(1) if x.ndim > 1 else x, 16000, subtype="PCM_16")
    refs[name] = r["text"]
first = sorted(r["speaker_id"] for r in talks)[0]
x, _ = sf.read(f"{SETS}/ted/{first}.wav", dtype="float32")
sf.write(f"{SETS}/latency.wav", x[: 20 * 16000], 16000, subtype="PCM_16")

os.makedirs(f"{SETS}/zh", exist_ok=True)
rows = list(csv.reader(open(f"{DATA}/data/cmn_hans_cn/test.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE))
with tarfile.open(f"{DATA}/data/cmn_hans_cn/audio/test.tar.gz") as tf:
    audio = {os.path.basename(m.name): tf.extractfile(m).read() for m in tf if m.isfile()}
gap, cur, text, k = np.zeros(int(0.3 * 16000), np.float32), [], [], 0
for row in rows:
    x, sr = sf.read(io.BytesIO(audio[row[1]]), dtype="float32")
    assert sr == 16000 and x.ndim == 1
    cur += [x, gap]
    text.append(row[2])
    if sum(len(a) for a in cur) >= 300 * 16000:
        name = f"zh/fleurs-{k:02d}.wav"
        sf.write(f"{SETS}/{name}", np.concatenate(cur), 16000, subtype="PCM_16")
        refs[name], cur, text, k = "".join(text), [], [], k + 1
        if k == 12:
            break

jobs = []
for split, name in (("test-clean", "lsc"), ("test-other", "lso")):
    os.makedirs(f"{SETS}/{name}", exist_ok=True)
    for t in glob.glob(f"{DATA}/LibriSpeech/{split}/*/*/*.trans.txt"):
        for line in open(t):
            uid, words = line.strip().split(" ", 1)
            refs[f"{name}/{uid}.wav"] = words
            jobs.append((os.path.join(os.path.dirname(t), uid + ".flac"), f"{SETS}/{name}/{uid}.wav"))


def convert(job):
    if not os.path.exists(job[1]):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", job[0], "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", job[1]], check=True)


with ThreadPoolExecutor(8) as ex:
    list(ex.map(convert, jobs))
json.dump(refs, open(f"{SETS}/refs.json", "w"), ensure_ascii=False, indent=0)
for s, n in (("ted", 11), ("zh", 12), ("lsc", 2620), ("lso", 2939)):
    assert sum(k.startswith(s + "/") for k in refs) == n, s
    print(s, n, "files")
