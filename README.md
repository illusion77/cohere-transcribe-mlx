# cohere-transcribe-mlx

Local speech recognition with [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) on Apple silicon, in one Python file on [MLX](https://github.com/ml-explore/mlx). On an M3 Max its throughput is 1.7–2.4× that of the fastest other implementation of the model on each of the three speed tests below, with similar error rates. It also runs the smaller [Nano](#nano) model (`--nano`), at 2.8–3.7× that throughput again.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.svg">
  <img alt="Throughput of six Cohere Transcribe 2.0 implementations on one Apple M3 Max" src="assets/speed-light.svg">
</picture>

## Install

Requires an Apple silicon Mac with macOS 14 or later, Python 3.11+ and ffmpeg (`brew install ffmpeg`).

```sh
uv tool install git+https://github.com/illusion77/cohere-transcribe-mlx
```

For word timestamps, install the `timestamps` extra, which adds mlx-audio:

```sh
uv tool install "cohere-transcribe-mlx[timestamps] @ git+https://github.com/illusion77/cohere-transcribe-mlx"
```

`pip install` takes the same arguments. The first run downloads the [8-bit weights](https://huggingface.co/mlx-community/cohere-transcribe-2.0-8bit) (2.6 GB) unless they are already in the Hugging Face cache; the first with `--nano`, [Nano's](https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-8bit) (0.6 GB).

## Usage

```sh
cohere-transcribe-mlx talk.mp4
cohere-transcribe-mlx --language zh lecture.m4a
cohere-transcribe-mlx --language en clips/*.wav
cohere-transcribe-mlx --nano meeting.mp3
```

- `--language`, `-l`: `ar de el en es fr it ja ko nl pl pt vi zh`, or `auto` (default).
- `--transcript-mode`: `verbatim` (default) or `clean`.
- `--timestamps`, `-t`: a `[start - end] word` line, in seconds, for each aligned word; words it cannot align are counted on stderr. Needs the `timestamps` extra.
- `--nano`: Cohere Transcribe 2.0 Nano instead of the full model (see [Nano](#nano)).
- `--model DIR`: a local copy of the weights instead of the Hugging Face cache (the full model's or Nano's).

Input is anything ffmpeg can decode, URLs included. Several files are batched together; each file's text is printed, as one line, once that file is done, preceded by `== <file>` when there are several. A file that cannot be read is reported on stderr and skipped, and the exit status is then 1.

## Accuracy

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/accuracy-dark.svg">
  <img alt="Word and character error rates of the six implementations" src="assets/accuracy-light.svg">
</picture>

All six have similar error rates. On LibriSpeech this engine scores 1.35% WER on test-clean and 2.54% on test-other; cohere-asr.c with the original BF16 weights scores 1.35% and 2.53%. Compared with it file by file, this engine makes the same number of errors on test-clean (95% interval −9 to +9), 2 more on test-other (−10 to +14) and 3 fewer on TED-LIUM (−7 to +1). On Mandarin (10.01–10.27% CER), one of the 12 files accounts for nearly all of the spread: there, three of the four 8-bit builds (this one, mlx-audio, CrispASR) make 29 more character errors than the BF16 builds.

The computation is mlx-audio's, with the same weights. Batching and the fused kernel change floating-point rounding, so where the model is nearly undecided the chosen word can differ: the two transcripts differ by 1.7–4.4 edits per 10,000 reference words (characters for Mandarin).

## Nano

`--nano` runs [Cohere Transcribe 2.0 Nano](https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-8bit) (8-bit) on the same engine: a smaller version of the same architecture, with 24 encoder layers 768 wide and 4 decoder layers, against 48 layers 1280 wide and 8. Same Mac, same test sets and method as the benchmarks above:

| | Full model | Nano |
|---|--:|--:|
| TED‑LIUM, 2.5 h | 167× | 609× |
| FLEURS Mandarin, 1 h | 158× | 577× |
| LibriSpeech test-clean | 136× | 379× |
| One 20 s clip | 0.48 s | 0.28 s |
| Peak memory | 5.8 GiB | 4.0 GiB |
| WER, TED‑LIUM | 1.94% | 2.03% |
| WER, LibriSpeech test-clean / test-other | 1.35% / 2.54% | 1.58% / 3.27% |
| CER, FLEURS Mandarin | 10.24% | 10.61% |

On the TED talks the difference in errors is within noise (22 more than the full model in BF16 over the 11 talks, 95% interval −4 to +52); on LibriSpeech Nano makes clearly more (test-clean +122, interval +85 to +158; test-other +387, +324 to +451).

## How it works

The engine follows mlx-audio's `cohere_asr_v2`: the same features, the same chunking (at most 35 s, cut at the quietest 0.1 s window in the last 5 s) and greedy decoding. One deliberate difference: audio shorter than 10 ms has no encoder frames and returns an empty transcript, where mlx-audio decodes it anyway. What changed is how the work reaches the GPU:

- **Encoder.** Up to 16 chunks per pass, packed so that the conformer layers (48; 24 in Nano) process only real frames outside attention. `q|k|v` and `gate|up` are one quantized matmul each, the macaron 0.5 is folded into `down_proj` (exact: a power of two), and GLU, depthwise convolution, batch norm and SiLU run as one Metal kernel.
- **Decoder.** Up to 64 chunks decode as one batch. Cross-attention keys and values are computed once and stored contiguously, the next step is queued before the current one is read back, and each layer alternates between two self-attention caches so that cache writes stay in place.
- **Files.** ffmpeg decodes up to eight files ahead, each into a bounded buffer. Chunks of consecutive files share encoder passes and decoder batches, so a folder of short clips is batched like one long recording. MLX's buffer cache is released after every batch, which keeps the 2.5 h TED-LIUM run under 6 GiB.
- **Timestamps.** mlx-audio's aligner. Its `ctc_forced_align` dynamic program, used across chunk boundaries and to refine word edges, runs in C (the same float64 operations, so the same path), compiled on first use when the Xcode command line tools are present; otherwise the Python version runs. With `--timestamps`, files are processed one at a time.

## Benchmarks

Six implementations, run one at a time on an Apple M3 Max (40-core GPU, 48 GB, macOS 15.6), each given the language and run without timestamps. Throughput is audio duration divided by wall time, model load included: the better of two runs. Latency is the median of three fresh processes after a warm-up.

| Engine | Weights | TED‑LIUM<br>2.5&nbsp;h | FLEURS<br>Mandarin<br>1&nbsp;h | LibriSpeech<br>clean<br>2,620&nbsp;clips | One<br>20&nbsp;s<br>clip | Peak<br>memory |
|---|---|--:|--:|--:|--:|--:|
| **cohere-transcribe-mlx** | 8-bit | **167×** | **158×** | **136×** | 0.48&nbsp;s | 5.8&nbsp;GiB |
| CrispASR | Q8_0 | 99× | 81× | 52× | 0.91&nbsp;s | 2.8&nbsp;GiB\* |
| cohere_transcribe_rs | BF16 | 92× | 86× | 40× | 1.42&nbsp;s | 17.7&nbsp;GiB |
| transcribe.cpp | Q8_0 | 75× | 75× | 57× | **0.47&nbsp;s** | 0.5&nbsp;GiB\* |
| mlx-audio | 8-bit | 62× | 64× | 41× | 1.00&nbsp;s | 8.9&nbsp;GiB |
| cohere-asr.c | BF16 | 48× | 48× | 47× | 1.34&nbsp;s | 4.7&nbsp;GiB |

Peak memory is the macOS peak memory footprint (`/usr/bin/time -l`) during TED-LIUM, the larger of the runs that recorded it (see bench/). \*The ggml engines memory-map their weights, which this figure does not count. Versions, data and scripts: [bench/](bench/).

## Limitations

- Apple silicon only (MLX and a Metal kernel).
- Greedy decoding only, as in the reference; the model's 14 languages.
- `--timestamps` relies on private mlx-audio APIs and needs mlx-audio 0.6 (0.6.12 or later).

## Acknowledgements

[Cohere](https://cohere.com) for the model (Apache 2.0) and [mlx-community](https://huggingface.co/mlx-community) for the 8-bit weights. The model code follows [mlx-audio](https://github.com/Blaizzy/mlx-audio)'s `cohere_asr_v2` (MIT; © 2026 Neywa Labs Inc.), itself adapted from Hugging Face Transformers' Cohere ASR v2 (Apache 2.0); the C alignment code translates mlx-audio's `ctc_align.py` (Apache 2.0). Thanks to the authors of the other implementations compared here. The charts embed subsets of Instrument Serif, Inter and JetBrains Mono ([SIL Open Font License 1.1](https://openfontlicense.org)).

## License

MIT, except for the third-party material listed in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
