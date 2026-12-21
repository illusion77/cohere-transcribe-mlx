# Benchmarks

Six implementations of Cohere Transcribe 2.0 on one Mac (Apple M3 Max, 40-core GPU, 48 GB, macOS 15.6), and this engine running Nano (`run.py nano`, added in v0.2.0 and run the same way; the main README's Nano section).

| Engine | Version | Runtime | Weights |
|---|---|---|---|
| cohere-transcribe-mlx | this repo, v0.1.0 | MLX 0.32.5 | [mlx-community 8-bit](https://huggingface.co/mlx-community/cohere-transcribe-2.0-8bit) |
| cohere-transcribe-mlx `--nano` (Nano) | this repo, v0.2.0 | MLX 0.32.5 | [mlx-community Nano 8-bit](https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-8bit) |
| [mlx-audio](https://github.com/Blaizzy/mlx-audio) | 0.6.12 (`1e3eb78`) | MLX 0.32.5 | mlx-community 8-bit |
| [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) | `fcdf11c` | ggml, Metal | [Q8_0](https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf) |
| [CrispASR](https://github.com/CrispStrobe/CrispASR) | `1c8cfaa` | ggml, Metal | [Q8_0](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF) |
| [cohere-asr.c](https://github.com/antirez/cohere-asr.c) | `41d2e04` | C, Metal | [BF16](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) |
| [cohere_transcribe_rs](https://github.com/second-state/cohere_transcribe_rs) | v2.0.0 | MLX | BF16 |

Each run is one fresh process that loads the model once and transcribes every file of a test set in order, with the language given, timestamps off and no Hugging Face Hub check (`HF_HUB_OFFLINE=1`). Throughput is audio duration divided by wall time, model load included; memory is the peak memory footprint reported by `/usr/bin/time -l`. The README takes the better of two runs (test-other ran once and is scored for accuracy only); error rates come from the first complete run, and a run whose files do not match the set exactly is left out. The first TED-LIUM and FLEURS runs of the five other engines were made with an earlier version of `run.py` that logged resident set size, a different measure, so for those engines the memory figure comes from the second run alone. The published runs used an earlier copy of these scripts: the same commands, with the 8-bit weights read from the Hugging Face cache at the same revision, and no `HF_HUB_OFFLINE` for the throughput runs (mlx-audio then spends about 0.1 s per run on a Hub check). Python 3.13, ffmpeg 8.0.1. Latency (`latency.py`) is the median of three fresh processes on the first 20 s of a TED talk, after one warm-up.

## Test sets

| Set | Audio | Metric |
|---|---|---|
| `ted` | [TED-LIUM long-form](https://huggingface.co/datasets/distil-whisper/tedlium-long-form) test: 11 whole talks, 2.5 h | WER after Whisper's English normaliser |
| `zh` | [FLEURS](https://huggingface.co/datasets/google/fleurs) Mandarin test utterances in file order, 0.3 s apart, cut into 12 files of about 5 min, 1.0 h | CER on letters and digits, after NFKC and lower case |
| `lsc`, `lso` | [LibriSpeech](https://www.openslr.org/12) test-clean / test-other: 2,620 / 2,939 utterances, 5.4 / 5.3 h | WER after Whisper's English normaliser |

`score.py` also compares every engine with cohere-asr.c (BF16 weights) file by file: the net difference in errors, a 95% bootstrap interval over files, and the file with the largest difference; and this engine with mlx-audio, as edits between the two transcripts per 10,000 reference words (characters for Mandarin).

## Reproduce

Needs the Xcode command line tools, git, cmake, ffmpeg and uv, and about 28 GB. From this folder:

```sh
sh setup.sh
sh reproduce.sh
```

`setup.sh` fetches the data, weights and engines at the pinned versions and builds the test sets. `reproduce.sh` makes every run, then `scores.json` and `latency.json`; it stops at the first failure and refuses to mix with old runs in `results/`.

For the charts, put `InstrumentSerif-Regular.ttf`, `Inter[opsz,wght].ttf` and `JetBrainsMono[wght].ttf` from [Google Fonts](https://github.com/google/fonts/tree/main/ofl) in a folder and run `.venv/bin/python charts.py <folder>`; it writes `../assets/*.svg`, each with the subset of the fonts it uses.
