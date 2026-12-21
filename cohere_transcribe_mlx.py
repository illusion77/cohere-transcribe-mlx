"""Cohere Transcribe 2.0 (the full model or Nano, mlx-community 8-bit weights) on Apple silicon with MLX.

usage: cohere-transcribe-mlx [--language xx|auto] [--transcript-mode verbatim|clean] [--timestamps] [--nano] [--model DIR] file...
Any file ffmpeg reads. One line of text per file; with several files, each is preceded by "== <file>".
With --timestamps, one "[start - end] word" line per aligned word follows the text (needs mlx-audio).

The math is mlx-audio's cohere_asr_v2 generate(): chunks of at most 35 s cut at the quietest 0.1 s of their
last 5 s, the same features, greedy decoding. What changed is how it runs:
- ffmpeg decodes ahead and streams samples; chunks are encoded while the rest of a file is still decoding.
- Weights load lazily from the safetensors file; mlx-audio is not imported (only for --timestamps).
- Encoder: up to 16 chunks per pass, packed so only real frames reach the matmuls; q|k|v and gate|up as one
  quantized matmul each; the 0.5 macaron factor folded into down_proj (a power of two: exact);
  GLU + depthwise conv + BatchNorm (folded) + SiLU in one Metal kernel.
- Decoder: up to 64 chunks decoded together, contiguous cross-attention K/V, one step queued ahead of the CPU,
  two KV buffers per layer in turn so cache writes stay in place.
- Chunks of consecutive files share encoder passes and decoder batches, so many short files run batched too.
- --timestamps: mlx-audio's aligner, with its CTC forced-alignment DP in C (same float64 operations, same path).

The model code follows mlx-audio's cohere_asr_v2 (MIT; Copyright 2026 Neywa Labs Inc.), itself adapted from
Hugging Face Transformers' Cohere ASR v2 (Apache-2.0); the C DP translates mlx-audio's ctc_align.py (Apache-2.0).
"""
import argparse, math, os, platform, re, shutil, subprocess, sys, threading, unicodedata

SR, HOP = 16000, 160
CHUNK, SEARCH, WINDOW = 35 * SR, 5 * SR, 1600
ENC_GROUP, DEC_BATCH = 16, 64
AHEAD = 8  # files whose decoding starts ahead of time, so short files keep the batches full
PREFETCH_CAP, ACTIVE_CAP = 4 << 20, 64 << 20  # bytes of samples buffered ahead: files waiting, the current file
REPO = "mlx-community/cohere-transcribe-2.0-8bit"
NANO = "mlx-community/cohere-transcribe-2.0-nano-8bit"  # --nano: the small model (24 + 4 layers against 48 + 8)
ENC_LAYERS, DEC_LAYERS = 48, 8  # the full model's; main() reads them from the weights' config
LANGS = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")


class AudioError(Exception):
    pass


class Audio:
    """16 kHz mono 16-bit samples from ffmpeg, read in the background. The buffer holds the samples from `base` on;
    reading (and with it ffmpeg) pauses while `cap` bytes are buffered, until they are consumed or the cap is raised.
    Created first and started after, so that whoever holds it can always close it."""

    def __init__(self, path):
        self.path, self.buf, self.base, self.cap = path, bytearray(), 0, None
        self.exists = os.path.exists(path)  # a local name like "take:2.wav" is a file, not a protocol
        fd = re.fullmatch(r"/dev/fd/(\d+)", path)  # <(...) in the shell: checked now, before our own pipes exist
        self.fd = int(fd.group(1)) if fd and self.exists else None
        self.bad_fd = bool(fd) and not self.exists
        self.started = self.done = self.closed = False
        self.error = self.warning = self.proc = self.reader = self.err_reader = self.err_exc = None
        self.err = b""
        self.fallback = f"{path}: reading the audio failed"
        self.cv = threading.Condition()

    def start(self, cap):
        self.started, self.cap = True, cap
        if not self.bad_fd and self.fd is None:
            self.exists = os.path.exists(self.path)
        try:
            if self.bad_fd:
                raise OSError("not an open file descriptor")
            self.proc = subprocess.Popen(
                ["ffmpeg", "-nostdin", "-v", "error", "-i", "file:" + self.path if self.exists else self.path,
                 "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                pass_fds=(self.fd,) if self.fd is not None else ())
            t = threading.Thread(target=self._stderr, daemon=True)
            t.start()
            self.err_reader = t
            t = threading.Thread(target=self._read, daemon=True)
            t.start()
            self.reader = t
        except Exception as e:  # ffmpeg or a thread did not start: this file fails, the others go on
            error = self.fallback
            try:
                error = f"{self.path}: {e}"
            except Exception:
                pass
            finally:
                with self.cv:
                    self.error, self.done = error, True
                    self.cv.notify_all()
                self.reap()

    def _stderr(self):
        try:
            while data := self.proc.stderr.read1(4096):
                self.err = (self.err + data)[-4096:]
        except BaseException as e:  # the file fails: tell its reader now, then stop ffmpeg
            with self.cv:
                self.err_exc = e
                self.cv.notify_all()
            try:
                self.proc.kill()
            except BaseException:
                pass

    def _read(self):
        failed = error = warning = None
        try:
            while True:
                with self.cv:
                    while not self.closed and self.cap is not None and len(self.buf) >= self.cap:
                        self.cv.wait()
                    if self.closed:
                        break
                    room = (1 << 20) if self.cap is None else min(1 << 20, self.cap - len(self.buf))
                data = self.proc.stdout.read1(room)
                if not data:
                    break
                with self.cv:
                    if self.closed:
                        break
                    self.buf += data
                    self.cv.notify_all()
        except BaseException as e:  # e.g. MemoryError: report it rather than leave the reader of this file waiting
            failed = e
        finally:
            try:
                if self.closed or failed is not None:
                    try:
                        self.proc.kill()
                    except OSError:
                        pass
                code = self.proc.wait()
                self.err_reader.join()
                failed = failed if failed is not None else self.err_exc
                msg = self.err.decode(errors="replace").strip()
                if failed is not None:
                    error = f"{self.path}: {failed!r}"
                elif code and not self.closed:
                    error = f"{self.path}: {msg or f'ffmpeg exited with {code}'}"
                elif msg:  # decoded, with complaints (a damaged file): keep the audio, pass the message on
                    warning = f"{self.path}: {msg}"
            except BaseException:
                error = error or self.fallback
            finally:
                with self.cv:
                    self.error, self.warning, self.done = error, warning, True
                    self.cv.notify_all()

    def wait(self, n):
        """Block until n samples are in or the file has ended; return (samples so far, ended). AudioError if ffmpeg failed."""
        with self.cv:
            while not self.done and self.err_exc is None and self.base + len(self.buf) // 2 < n:
                self.cv.wait()
            if self.error or self.err_exc is not None:
                msg = self.error or self.fallback
                if not self.error:
                    try:
                        msg = f"{self.path}: {self.err_exc!r}"
                    except Exception:
                        pass
                raise AudioError(msg)
            return self.base + len(self.buf) // 2, self.done

    def get(self, a, b):
        with self.cv:
            raw = bytes(self.buf[2 * (a - self.base) : 2 * (b - self.base)])
        return np.frombuffer(raw, np.int16).astype(np.float32) / 32768

    def drop(self, n):
        """Samples before n are no longer needed."""
        with self.cv:
            del self.buf[: 2 * (n - self.base)]
            self.base = n
            self.cv.notify_all()

    def set_cap(self, cap):
        with self.cv:
            self.cap = cap
            self.cv.notify_all()

    def close(self):
        """Stop ffmpeg and the readers; safe to call at any point, and twice."""
        with self.cv:
            self.closed = True
            self.buf = bytearray()
            self.cv.notify_all()
        try:
            if self.proc and self.proc.poll() is None:
                self.proc.kill()
        except OSError:
            pass
        if self.reader:
            self.reader.join(timeout=5)
        else:  # the stdout reader never ran, so nothing else reaps ffmpeg
            self.reap()

    def reap(self):
        for step in (lambda: self.proc and self.proc.kill(), lambda: self.proc and self.proc.wait(timeout=5),
                     lambda: self.err_reader and self.err_reader.join(timeout=5)):
            try:
                step()
            except Exception:
                pass


def chunks(audio):
    """Yield (start, end, samples) like mlx-audio: ≤35 s, cut at the quietest 0.1 s window of the last 5 s."""
    pos = 0
    while True:
        n, _ = audio.wait(pos + CHUNK + 1)
        if pos >= n:
            return
        end = min(pos + CHUNK, n)
        if end < n:
            start = end - SEARCH
            seg = mx.array(audio.get(start, end))
            cands = range(0, SEARCH - WINDOW, WINDOW)
            energy = mx.stack([mx.mean(seg[i : i + WINDOW] ** 2) for i in cands]).tolist()
            end = start + cands[min(range(len(cands)), key=energy.__getitem__)]
        yield pos, end, audio.get(pos, end)
        audio.drop(end)
        pos = end


# ---- features: mlx-audio's CohereAudioFrontend, op for op ---------------------------------

def frontend_constants():
    """The STFT window and slaney mel filterbank mlx-audio builds, with its float32 operations (the same bits)."""
    window = mx.array([0.5 * (1 - math.cos(2 * math.pi * n / 399)) for n in range(400)])  # Hann, 25 ms
    window = mx.concatenate([mx.zeros((56,)), window, mx.zeros((56,))])  # centred in n_fft = 512
    f_sp, logstep = 200.0 / 3, math.log(6.4) / 27.0
    m_max = 1000.0 / f_sp + math.log(8000.0 / 1000.0) / logstep
    freqs = mx.linspace(0, 8000, 257, dtype=mx.float32)
    m = mx.linspace(0.0, m_max, 130, dtype=mx.float32)
    f = mx.where(m >= 1000.0 / f_sp, 1000.0 * mx.exp(logstep * (m - 1000.0 / f_sp)), 0.0 + f_sp * m)
    diff = f[1:] - f[:-1]
    slopes = mx.expand_dims(f, 0) - mx.expand_dims(freqs, 1)
    fb = mx.maximum(mx.zeros_like(slopes[:, :-2]), mx.minimum(-slopes[:, :-2] / diff[:-1], slopes[:, 2:] / diff[1:]))
    fb = fb * mx.expand_dims(2.0 / (f[2:130] - f[:128]), 0)
    return window, fb.moveaxis(0, 1)


def features(waves):
    mels, lens = [], []
    for w in waves:
        x = mx.array(w)
        n = x.shape[0]
        if DITHER > 0:
            x = x + DITHER * mx.random.normal(shape=x.shape, key=mx.random.key(n), dtype=mx.float32)
        if n > 1:
            x = mx.concatenate([x[:1], x[1:] - 0.97 * x[:-1]], axis=0)
        x = mx.pad(x, [(256, 256)])
        frames = 1 + (x.shape[0] - 512) // HOP
        spec = mx.fft.rfft(mx.as_strided(x, shape=(frames, 512), strides=(HOP, 1)) * WIN)
        mel = mx.log(FB @ mx.square(mx.abs(spec)).astype(mx.float32).T + 2**-24)
        L = min(n // HOP, mel.shape[1])
        if L > 0:
            v = mel[:, :L]
            mean = mx.mean(v, axis=1, keepdims=True)
            var = mx.sum((v - mean) ** 2, axis=1, keepdims=True) / (L - 1) if L > 1 else mx.zeros_like(mean)
            mel = (mel - mean) / (mx.sqrt(var) + 1e-5)
        if L < mel.shape[1]:
            mel = mx.where(mx.arange(mel.shape[1])[None, :] < L, mel, 0.0)
        mels.append(mel.T)
        lens.append(L)
    F = max(m.shape[0] for m in mels)
    mels = [mx.pad(m, ((0, F - m.shape[0]), (0, 0))) if m.shape[0] < F else m for m in mels]
    return mx.stack(mels).astype(mx.bfloat16), mx.array(lens, dtype=mx.int32)


# ---- weights --------------------------------------------------------------------------------

def model_dir(need, local=None):
    """A local copy if given; else the cached snapshot, read straight from disk (the hub's online check costs
    ~0.15 s); else download it."""
    if local:
        missing = [f for f in need if not os.path.isfile(os.path.join(local, f))]
        if missing:
            sys.exit(f"{local} has no {', '.join(missing)}")
        return local
    env = os.environ.get
    hub = env("HF_HUB_CACHE") or env("HUGGINGFACE_HUB_CACHE") or os.path.join(
        env("HF_HOME") or os.path.join(env("XDG_CACHE_HOME") or "~/.cache", "huggingface"), "hub")
    root = os.path.join(os.path.expanduser(hub), f"models--{REPO.replace('/', '--')}")
    try:
        path = os.path.join(root, "snapshots", open(os.path.join(root, "refs", "main")).read().strip())
        if all(os.path.isfile(os.path.join(path, f)) for f in need):
            return path
    except OSError:
        pass
    from huggingface_hub import snapshot_download
    path = snapshot_download(REPO)
    missing = [f for f in need if not os.path.isfile(os.path.join(path, f))]
    if missing:
        sys.exit(f"{REPO} has no {', '.join(missing)}")
    return path


class Weights:
    """Lazy safetensors arrays, plus the fused forms built on first use."""

    def __init__(self, path):
        self.w = mx.load(os.path.join(path, "model.safetensors"))
        self.cache = {}

    def __getitem__(self, k):
        return self.w[k]

    def q(self, *names, scale=None):
        """Quantized linear weights (w, scales, biases, bias|None); several names = rows stacked."""
        key = names if scale is None else names + (scale,)
        if key not in self.cache:
            parts = [[self.w.pop(f"{n}.{s}") for n in names] for s in ("weight", "scales", "biases")]
            w, s, b = (p[0] if len(p) == 1 else mx.concatenate(p) for p in parts)
            bias = [self.w.pop(f"{n}.bias") for n in names if f"{n}.bias" in self.w]
            bias = (bias[0] if len(bias) == 1 else mx.concatenate(bias)) if bias else None
            if scale is not None:  # exact for a power of two
                s, b = s * scale, b * scale
                bias = None if bias is None else bias * scale
            self.cache[key] = (w, s, b, bias)
        return self.cache[key]

    def conv(self, p):
        """Depthwise conv with eval-mode BatchNorm folded in: (K, D) float32 taps and bias; pointwise convs."""
        if p not in self.cache:
            g = lambda k: self.w.pop(f"{p}.{k}")
            gamma, beta, mean, var = g("norm.weight"), g("norm.bias"), g("norm.running_mean"), g("norm.running_var")
            s = gamma.astype(mx.float32) / mx.sqrt(var.astype(mx.float32) + 1e-5)
            taps = g("depthwise_conv.weight")[:, :, 0].T.astype(mx.float32) * s
            bias = (g("depthwise_conv.bias").astype(mx.float32) - mean) * s + beta
            self.cache[p] = (taps, bias, g("pointwise_conv1.weight")[:, 0, :].T, g("pointwise_conv1.bias"),
                             g("pointwise_conv2.weight")[:, 0, :].T, g("pointwise_conv2.bias"))
        return self.cache[p]


def lin(x, q):
    w, s, b, bias = q
    y = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=8)
    return y if bias is None else y + bias


def rms(x, w):
    return mx.fast.rms_norm(x, w, EPS)


# ---- encoder ---------------------------------------------------------------------------------

_CONV_SRC = """
uint d = thread_position_in_grid.x, t = thread_position_in_grid.y;
uint D = w_shape[1];
if (d >= D) return;
int a = lo[t], z = hi[t];
float acc = b[d];
for (int k = 0; k < K; ++k) {
  int r = int(t) + k - H;
  if (r >= a && r < z) {
    float u = float(g[r * 2 * D + d]), v = float(g[r * 2 * D + D + d]);
    acc += u / (1.0f + metal::exp(-v)) * w[k * D + d];
  }
}
out[t * D + d] = static_cast<bfloat16_t>(acc / (1.0f + metal::exp(-acc)));
"""
_conv_kernel = None


def conv_module(W, p, x, lo, hi):
    global _conv_kernel
    if _conv_kernel is None:
        _conv_kernel = mx.fast.metal_kernel(name="cohere_glu_dwconv_bn_silu", source=_CONV_SRC,
                                            input_names=["g", "w", "b", "lo", "hi"], output_names=["out"])
    taps, bias, w1, b1, w2, b2 = W.conv(p)
    g = mx.addmm(b1, x, w1)
    K, D = taps.shape
    y = _conv_kernel(inputs=[g, taps, bias, lo, hi], template=[("K", K), ("H", K // 2)], grid=(D, x.shape[0], 1),
                     threadgroup=(256, 1, 1), output_shapes=[x.shape], output_dtypes=[x.dtype])[0]
    return mx.addmm(b2, y, w2)


def ff(W, p, x):
    gu = lin(x, W.q(f"{p}.gate_proj", f"{p}.up_proj"))
    F = gu.shape[-1] // 2
    return lin(nn.silu(gu[..., :F]) * gu[..., F:], W.q(f"{p}.down_proj", scale=0.5))


def subsample(W, x, lengths):
    x = x * (mx.arange(x.shape[1])[None, :] < lengths[:, None])[:, :, None].astype(x.dtype)
    x = x[:, :, :, None]
    p = "model.encoder.subsampler.layers"
    for i, stride, groups, act in ((0, 2, 1, True), (2, 2, 256, False), (3, 1, 1, True),
                                   (5, 2, 256, False), (6, 1, 1, True)):
        w = W[f"{p}.{i}.weight"]
        pad = w.shape[1] // 2
        x = mx.conv2d(x, w, stride=stride, padding=pad, groups=groups) + W[f"{p}.{i}.bias"]
        if stride != 1:
            lengths = (lengths - 1) // stride + 1
        x = x * (mx.arange(x.shape[1])[None, :] < lengths[:, None])[:, :, None, None].astype(x.dtype)
        if act:
            x = nn.silu(x)
    x = x.transpose(0, 1, 3, 2).reshape(x.shape[0], x.shape[1], -1)
    return lin(x, W.q("model.encoder.subsampler.linear")), lengths


def encode(W, feats, lens, capture=()):
    """Encoder output projected for the decoder, (B, T, 1024), with the valid-frame mask (B, T)."""
    x, lengths = subsample(W, feats, lens)
    B, T, D = x.shape
    L = lengths.tolist()
    offs = np.cumsum([0] + L)
    N = int(offs[-1])
    flat = np.concatenate([b * T + np.arange(n) for b, n in enumerate(L)]).astype(np.int32)
    idx = np.full((B, T), N, np.int32)
    lo, hi = np.empty(N, np.int32), np.empty(N, np.int32)
    for b, n in enumerate(L):
        idx[b, :n] = offs[b] + np.arange(n)
        lo[offs[b] : offs[b + 1]], hi[offs[b] : offs[b + 1]] = offs[b], offs[b + 1]
    flat, idx, lo, hi = map(mx.array, (flat, idx, lo, hi))
    valid = mx.arange(T)[None, :] < lengths[:, None]
    mask = valid[:, None, None, :]
    H, hd = 8, D // 8

    def unpack(y):  # packed rows (N, …) -> (B, T, …), zeros on padding
        return mx.concatenate([y, mx.zeros((1,) + y.shape[1:], y.dtype)])[idx]

    x = x.reshape(B * T, D)[flat]
    states = {}
    for i in range(ENC_LAYERS):
        p = f"model.encoder.layers.{i}"
        x = x + ff(W, f"{p}.feed_forward1", rms(x, W[f"{p}.norm_feed_forward1.weight"]))
        h = rms(x, W[f"{p}.norm_self_att.weight"])
        qkv = lin(h, W.q(f"{p}.self_attn.q_proj", f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj"))
        q, k, v = (qkv[:, j * D : (j + 1) * D].reshape(N, H, hd) for j in range(3))
        q = unpack(rms(q, W[f"{p}.self_attn.q_norm.weight"])).transpose(0, 2, 1, 3)
        k = unpack(rms(k, W[f"{p}.self_attn.k_norm.weight"])).transpose(0, 2, 1, 3)
        v = unpack(v).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, hd, traditional=False, base=THETA, scale=1.0, offset=0)
        k = mx.fast.rope(k, hd, traditional=False, base=THETA, scale=1.0, offset=0)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd**-0.5, mask=mask)
        x = x + lin(o.transpose(0, 2, 1, 3).reshape(B * T, D)[flat], W.q(f"{p}.self_attn.o_proj"))
        x = x + conv_module(W, f"{p}.conv", rms(x, W[f"{p}.norm_conv.weight"]), lo, hi)
        x = x + ff(W, f"{p}.feed_forward2", rms(x, W[f"{p}.norm_feed_forward2.weight"]))
        if i in capture:
            states[i] = unpack(x)
        if i % 4 == 3:
            mx.async_eval(x)
    memory = unpack(lin(rms(x, W["model.encoder.out_norm.weight"]), W.q("model.decoder.proj")))
    return memory, valid, states


# ---- decoder ---------------------------------------------------------------------------------

def decode(W, prompt, memory, valid, budget):
    """Greedy tokens for each row of memory (B, T, 1024), all rows at once."""
    B, T, _ = memory.shape
    P = "model.decoder.layers"
    cross_mask = valid[:, None, None, :]
    cross = []
    for l in range(DEC_LAYERS):  # cross-attention keys and values, once, contiguous
        kv = lin(memory, W.q(f"{P}.{l}.encoder_attn.k_proj", f"{P}.{l}.encoder_attn.v_proj"))
        k = rms(kv[..., :1024].reshape(B, T, 8, 128), W[f"{P}.{l}.encoder_attn.k_norm.weight"])
        v = kv[..., 1024:].reshape(B, T, 8, 128)
        cross.append((mx.contiguous(k.transpose(0, 2, 1, 3)), mx.contiguous(v.transpose(0, 2, 1, 3))))
    # Two KV buffers per layer, used in turn: step s writes buffer s % 2, which step s - 1 does not read,
    # so the write is in place (nothing still reads it) while the next step is queued ahead of the CPU.
    # Each write carries the previous step's keys too, which that buffer has not seen yet.
    cap = 256
    K = [[mx.zeros((B, 4, cap, 128), mx.bfloat16) for _ in range(2)] for _ in range(DEC_LAYERS)]
    V = [[mx.zeros((B, 4, cap, 128), mx.bfloat16) for _ in range(2)] for _ in range(DEC_LAYERS)]
    last = [None] * 8  # (start, k, v) written by the previous step
    emb = W.q("model.decoder.embed_tokens")
    pos, turn = 0, 0

    def step(ids):
        nonlocal pos, cap, turn
        n = ids.shape[1]
        if pos + n > cap:
            grow = 256 * ((pos + n - cap + 255) // 256)
            for c in (K, V):
                for l in range(DEC_LAYERS):
                    c[l] = [mx.concatenate([b, mx.zeros((B, 4, grow, 128), mx.bfloat16)], axis=2) for b in c[l]]
            cap += grow
        w, s, b, _ = emb
        x = mx.dequantize(w[ids], s[ids], b[ids], group_size=64, bits=8)
        mask = "causal" if n > 1 else None
        for l in range(DEC_LAYERS):
            p = f"{P}.{l}"
            h = rms(x, W[f"{p}.input_layernorm.weight"])
            qkv = lin(h, W.q(f"{p}.self_attn.q_proj", f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj"))
            q = rms(qkv[..., :1024].reshape(B, n, 8, 128), W[f"{p}.self_attn.q_norm.weight"]).transpose(0, 2, 1, 3)
            k = rms(qkv[..., 1024:1536].reshape(B, n, 4, 128), W[f"{p}.self_attn.k_norm.weight"]).transpose(0, 2, 1, 3)
            v = qkv[..., 1536:].reshape(B, n, 4, 128).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, 128, traditional=False, base=THETA, scale=1.0, offset=pos)
            k = mx.fast.rope(k, 128, traditional=False, base=THETA, scale=1.0, offset=pos)
            start, kk, vv = (pos, k, v) if last[l] is None else (
                last[l][0], mx.concatenate([last[l][1], k], axis=2), mx.concatenate([last[l][2], v], axis=2))
            Kb, Vb = K[l][turn], V[l][turn]
            Kb[..., start : pos + n, :] = kk
            Vb[..., start : pos + n, :] = vv
            last[l] = (pos, k, v)
            o = mx.fast.scaled_dot_product_attention(q, Kb[..., : pos + n, :], Vb[..., : pos + n, :],
                                                     scale=128**-0.5, mask=mask)
            x = x + lin(o.transpose(0, 2, 1, 3).reshape(B, n, 1024), W.q(f"{p}.self_attn.o_proj"))
            h = rms(x, W[f"{p}.post_attention_layernorm.weight"])
            q = rms(lin(h, W.q(f"{p}.encoder_attn.q_proj")).reshape(B, n, 8, 128),
                    W[f"{p}.encoder_attn.q_norm.weight"]).transpose(0, 2, 1, 3)
            o = mx.fast.scaled_dot_product_attention(q, *cross[l], scale=128**-0.5, mask=cross_mask)
            x = x + lin(o.transpose(0, 2, 1, 3).reshape(B, n, 1024), W.q(f"{p}.encoder_attn.o_proj"))
            h = rms(x, W[f"{p}.final_layernorm.weight"])
            gu = lin(h, W.q(f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj"))
            x = x + lin(nn.silu(gu[..., :3072]) * gu[..., 3072:], W.q(f"{p}.mlp.down_proj"))
        pos += n
        turn ^= 1
        x = rms(x[:, -1:], W["model.decoder.norm.weight"])
        logits = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=8)
        return mx.argmax(logits[:, -1], axis=-1)

    y = step(mx.array([prompt] * B))
    mx.async_eval(y)
    out, done = [[] for _ in range(B)], [False] * B
    for n in range(budget):
        nxt = step(y[:, None]) if n + 1 < budget else None
        if nxt is not None:
            mx.async_eval(nxt)
        for r, t in enumerate(y.tolist()):
            if not done[r]:
                if t == EOS:
                    done[r] = True
                else:
                    out[r].append(t)
        if all(done) or nxt is None:
            break
        y = nxt
    return out


# ---- driver ----------------------------------------------------------------------------------

def is_cjk_text(text):
    def cjk(c):
        o = ord(c)
        return (0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0x20000 <= o <= 0x2A6DF or 0x2A700 <= o <= 0x2B73F
                or 0x2B740 <= o <= 0x2B81F or 0x2B820 <= o <= 0x2CEAF or 0xF900 <= o <= 0xFAFF or 0x2F800 <= o <= 0x2FA1F
                or 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF66 <= o <= 0xFF9F)
    letters = [c for c in text if unicodedata.category(c).startswith("L")]
    return 2 * sum(map(cjk, letters)) > len(letters)


class Job:
    """One input file: its chunk spans (in samples), their texts as they are decoded, or the error that stopped it."""

    def __init__(self):
        self.spans, self.texts, self.chunked, self.words, self.error, self.warning = [], {}, False, None, None, None

    def done(self):
        return self.chunked and (self.error is not None or len(self.texts) == len(self.spans))


def transcribe(W, paths, audios, prompt, budget, language, aligner, emit):
    """Transcribe paths in order; emit(i, text, words, warning, error) for each file once it and every file before it
    are done.
    Chunks of consecutive files share encoder passes and decoder batches; with --timestamps (alignment is
    per file) each file is finished before the next starts. audios: {index: Audio} already started."""
    jobs, group, pending = [], [], []  # group: (job, chunk, samples); pending: (job, chunk, memory row, valid row)
    out = 0

    def prefetch(i):  # local inputs start decoding ahead; URLs only when their turn comes (a server may not wait)
        for j in range(i, min(i + AHEAD, len(paths))):
            if j not in audios:
                audios[j] = Audio(paths[j])
            if audios[j].exists and not audios[j].started:
                audios[j].start(PREFETCH_CAP)

    def emit_ready():
        nonlocal out
        while out < len(jobs) and jobs[out].done():
            job = jobs[out]
            if job.error:
                emit(out, None, None, job.warning, job.error)
            else:
                texts = [job.texts[k] for k in range(len(job.spans))]
                no_space = language in ("ja", "zh") or (language is None and is_cjk_text("".join(texts)))
                emit(out, ("" if no_space else " ").join(texts), job.words, job.warning, None)
            jobs[out] = None
            out += 1

    def flush():
        if not pending:
            return
        T = max(m.shape[1] for _, _, m, _ in pending)
        mem = mx.concatenate([mx.pad(m, ((0, 0), (0, T - m.shape[1]), (0, 0))) for _, _, m, _ in pending])
        val = mx.concatenate([mx.pad(v, ((0, 0), (0, T - v.shape[1]))) for _, _, _, v in pending])
        for (job, k, _, _), toks in zip(pending, decode(W, prompt, mem, val, budget)):
            job.texts[k] = TOK.decode(toks, skip_special_tokens=True).strip()
        pending.clear()
        # MLX keeps freed buffers for reuse. Every group has different shapes, so over a long run they pile up
        # (tens of GiB over hours of audio); releasing them after each group and batch costs no measurable time.
        mx.clear_cache()
        if aligner:
            aligner.align(jobs[-1].texts, final=False)
        emit_ready()

    def run():
        limit = ENC_GROUP if aligner and aligner.per_chunk else DEC_BATCH
        feats, lens = features([w for _, _, w in group])
        live = [j for j, n in enumerate(lens.tolist()) if n > 0]  # under 10 ms of audio: no frames, text ""
        for j, (job, k, _) in enumerate(group):
            if j not in live:
                job.texts[k] = ""
        states = {}
        if live:
            memory, valid, states = encode(W, feats, lens, aligner.layers if aligner else ())
            sel = mx.array(live)
            rows = list(zip(live, memory[sel], valid[sel]))
            mx.eval([m for _, m, _ in rows], [v for _, _, v in rows], states)
            mx.clear_cache()  # see flush()
            if len(pending) + len(rows) > limit:
                flush()
            for j, m, v in rows:
                pending.append((*group[j][:2], m[None], v[None]))
        if aligner:
            for j, (job, k, w) in enumerate(group):
                aligner.add(states, feats, lens, j, job.spans[k][0], w)
        group.clear()
        if len(pending) >= limit:
            flush()

    for i in range(len(paths)):
        job = Job()
        jobs.append(job)
        audio = None
        try:
            prefetch(i)
            audio = audios[i]
            # With --timestamps the reference picks whole-file or per-chunk alignment from the file length: read
            # until the length is known or past the point where it must be per chunk, then stream as usual.
            cap = 2 * aligner.limit + (1 << 20) if aligner else ACTIVE_CAP
            if audio.started:
                audio.set_cap(cap)
            else:
                audio.start(cap)
            if aligner:  # (the cap stays: lowering it now would stall a stream while ~1 h of buffer drains)
                aligner.start(audio.wait(aligner.limit)[0], language)
            for a, b, w in chunks(audio):
                group.append((job, len(job.spans), w))
                job.spans.append((a, b))
                if len(group) == ENC_GROUP:
                    run()
        except AudioError as e:  # this file is dropped, the others go on
            job.error = str(e)
            group[:] = [g for g in group if g[0] is not job]
            pending[:] = [p for p in pending if p[0] is not job]
        finally:
            if audio:
                audio.close()
                del audios[i]
        job.warning = audio.warning if audio else None
        if aligner and not job.error:
            if group:
                run()
            flush()
            job.words = aligner.words(job.spans, job.texts)
        job.chunked = True  # only now, with its words: flush() emits whatever is done
        emit_ready()
    if group:
        run()
    flush()
    emit_ready()


_CTC_C = r"""
#include <math.h>
#include <stdlib.h>
/* mlx-audio's ctc_forced_align DP (numpy, one Python iteration per frame) in C: the same float64
   operations in the same order, ties to the first of stay/advance/skip, so the same path. */
long ctc_align(const double *lp, long T, long C, const long *states, const unsigned char *skip, long S,
               int complete, long *labels, double *scores) {
    double *prev = malloc(S * sizeof(double)), *next = malloc(S * sizeof(double));
    unsigned char *bp = malloc((size_t)T * S);
    if (!prev || !next || !bp) { free(prev); free(next); free(bp); return -2; }
    for (long s = 0; s < S; s++) prev[s] = -INFINITY;
    prev[0] = lp[states[0]];
    if (S > 1) prev[1] = lp[states[1]];
    for (long t = 1; t < T; t++) {
        const double *row = lp + t * C;
        for (long s = 0; s < S; s++) {
            double best = prev[s], v; unsigned char k = 0;
            v = s >= 1 ? prev[s - 1] : -INFINITY;
            if (v > best) { best = v; k = 1; }
            v = (s >= 2 && skip[s]) ? prev[s - 2] : -INFINITY;
            if (v > best) { best = v; k = 2; }
            bp[t * S + s] = k;
            next[s] = best + row[states[s]];
        }
        double *tmp = prev; prev = next; next = tmp;
    }
    long state;
    if (complete) {
        state = prev[S - 2] > prev[S - 1] ? S - 2 : S - 1;
        if (!isfinite(prev[state])) { free(prev); free(next); free(bp); return -1; }
    } else {
        state = 0;
        for (long s = 1; s < S; s++) if (prev[s] > prev[state]) state = s;
    }
    for (long t = T - 1; t >= 0; t--) {
        labels[t] = states[state];
        scores[t] = lp[t * C + labels[t]];
        if (t) state -= bp[t * S + state];
    }
    free(prev); free(next); free(bp);
    return 0;
}
"""


def ctc_library():
    """The C DP below as a ctypes function, compiled once into the user cache; None if it cannot be built or loaded."""
    import ctypes, hashlib, tempfile
    cache = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "cohere-transcribe-mlx")
    lib = os.path.join(cache, f"ctc_align-{hashlib.sha256(_CTC_C.encode()).hexdigest()[:12]}.dylib")
    try:
        if os.path.exists(lib):
            try:
                return ctypes.CDLL(lib).ctc_align
            except (OSError, AttributeError):
                pass  # damaged: build a new one over it
        # without the command line tools, /usr/bin/cc offers to install them on every call: check first
        if not shutil.which("cc") or subprocess.run(["xcode-select", "-p"], capture_output=True).returncode:
            return None
        os.makedirs(cache, exist_ok=True)
    except OSError:
        return None
    fn = None
    try:
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            src, out = os.path.join(tmp, "ctc_align.c"), os.path.join(tmp, "ctc_align.dylib")
            open(src, "w").write(_CTC_C)
            if subprocess.run(["cc", "-O2", "-shared", "-o", out, src], capture_output=True).returncode:
                return None
            fn = ctypes.CDLL(out).ctc_align  # loaded from its own new path, then published atomically:
            os.replace(out, lib)  # a concurrent run sees the old file or this one, never half of one
    except (OSError, AttributeError):
        pass
    return fn


def fast_ctc(A):
    """Swap mlx-audio's per-frame Python DP for the C one above, when it can be built."""
    import ctypes
    ctc_align = ctc_library()
    if ctc_align is None:
        return
    P = np.ctypeslib.ndpointer
    ctc_align.restype = ctypes.c_long
    ctc_align.argtypes = [P(np.float64, flags="C"), ctypes.c_long, ctypes.c_long, P(np.int64, flags="C"),
                            P(np.uint8, flags="C"), ctypes.c_long, ctypes.c_int, P(np.int64, flags="C"),
                            P(np.float64, flags="C")]

    def ctc_forced_align(log_probs, targets, blank, require_complete=False):
        log_probs = np.ascontiguousarray(log_probs, dtype=np.float64)
        targets = np.asarray(targets, dtype=np.int64)
        T, C = log_probs.shape
        if T == 0 or len(targets) == 0:
            return np.full(T, blank, dtype=np.int64), np.zeros(T)
        states = np.full(2 * len(targets) + 1, blank, dtype=np.int64)
        states[1::2] = targets
        skip = np.zeros(len(states), dtype=np.uint8)
        skip[2:] = (states[2:] != blank) & (states[2:] != states[:-2])
        labels, scores = np.empty(T, np.int64), np.empty(T, np.float64)
        rc = ctc_align(log_probs, T, C, states, skip, len(states), int(require_complete), labels, scores)
        if rc == -2:
            raise MemoryError(f"CTC alignment of {T} frames x {len(states)} states")
        if rc < 0:
            raise ValueError("Not enough valid frames for complete CTC alignment")
        return labels, scores

    A.ctc_forced_align = ctc_forced_align


class Aligner:
    """--timestamps: mlx-audio's alignment heads and ReferenceAligner, fed the same per-chunk data."""

    def __init__(self, path):
        from mlx_audio.stt import load
        from mlx_audio.stt.models.cohere_asr_v2 import alignment as A, cohere_asr_v2 as C
        self.A, self.C = A, C
        fast_ctc(A)
        self.m = load(path, lazy=True)
        c = self.m.config
        self.layers = (c.word_timestamp_layer, c.word_boundary_layer)
        fe = self.m._frontend.config
        self.aligner = A.ReferenceAligner(
            self.m._tokenizer, window=c.word_boundary_window_frames, penalty=c.word_boundary_penalty,
            min_duration=c.word_boundary_min_duration_frames, subsampling_factor=c.encoder_config["subsampling_factor"],
            alignment_tokenizer=self.m._alignment_tokenizer, hop_duration=fe.hop_length / fe.sample_rate)
        if self.aligner.blank + 1 != c.word_timestamp_vocab_size:
            raise ValueError("Tokenizer and word timestamp vocabulary do not match")
        lo, hi = 0, 1 << 40  # the shortest file that is aligned chunk by chunk (the rule only grows with n)
        while lo < hi:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if self.per_chunk_for(mid) else (mid + 1, hi)
        self.limit = lo

    def per_chunk_for(self, n):
        """The reference's rule: past 4 GiB of alignment logits for n samples, align chunk by chunk."""
        c = self.m.config
        frames = n // HOP
        heads = frames // c.encoder_config["subsampling_factor"] + math.ceil(n / (CHUNK - SEARCH))
        return (heads * c.word_timestamp_vocab_size + 2 * frames) * 4 > 4 * 1024**3

    def start(self, n, language):
        """Per file, with n samples read: the whole file, or at least self.limit of it (per chunk either way)."""
        self.per_chunk = self.per_chunk_for(n)
        self.language, self.stamps, self.next, self.timed, self.missed, self.errors = language, [], 0, [], [], []

    def add(self, states, feats, lens, j, start, samples):
        A = self.A
        length = int(lens[j].item())
        ctc, boundary = self.m._alignment_logits({k: v[j : j + 1] for k, v in states.items()}, feats[j : j + 1], length)
        self.stamps.append({"ctc": ctc, "boundary": boundary, "length": length, "offset": start / SR,
                            "silence_spans": A._detect_quiet_spans(samples, SR),
                            "edge_silence_spans": A._detect_quiet_spans(samples, SR, min_duration=A.QUIET_EDGE_MIN_DURATION),
                            "frame_rms": A._frame_rms(samples, SR)})

    def align(self, texts, final):
        if self.per_chunk:
            runs = [[i] for i in range(self.next, len(self.stamps))]
        elif final:
            runs = [list(range(len(self.stamps)))]
        else:
            return
        for run in runs:
            timed, missed, error = self.aligner.align_across(None, self.language,
                                                             [dict(self.stamps[i], text=texts[i]) for i in run])
            offset = len(self.timed) + len(self.missed)
            self.timed.extend(timed)
            self.missed.extend({**w, "index": offset + w["index"]} for w in missed)
            if error:
                self.errors.append(error)
            for i in run:
                self.stamps[i] = None  # free the logits
        self.next = len(self.stamps)

    def words(self, spans, texts):
        self.align(texts, final=True)
        segments = [{"start": a / SR, "end": b / SR, "text": texts[i]} for i, (a, b) in enumerate(spans)]
        self.C._assign_timed_words(segments, self.timed)
        if self.missed:
            print(f"Cohere ASR: {len(self.missed)} unaligned words ({' '.join(self.errors) or None})", file=sys.stderr)
        return [w for seg in segments for w in seg["words"]]


def main():
    p = argparse.ArgumentParser(prog="cohere-transcribe-mlx",
                                description="Cohere Transcribe 2.0 on Apple silicon (MLX). Any file ffmpeg reads.")
    p.add_argument("--language", "-l", default="auto", help=f"{' '.join(LANGS)} or auto (default)")
    p.add_argument("--transcript-mode", default="verbatim", choices=["verbatim", "clean"])
    p.add_argument("--timestamps", "-t", action="store_true", help="word timestamps (needs mlx-audio)")
    p.add_argument("--nano", action="store_true", help=f"Cohere Transcribe 2.0 Nano ({NANO}): about twice as fast")
    p.add_argument("--model", metavar="DIR", help="a local copy of the weights (default: the Hugging Face cache)")
    p.add_argument("files", nargs="+")
    a = p.parse_args()
    if (getattr(sys.stdout, "encoding", "") or "").lower().replace("-", "") == "utf8" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="surrogateescape")  # file names that are not UTF-8 print as they are
    if a.language != "auto" and a.language not in LANGS:
        sys.exit(f"unsupported language: {a.language} (one of {' '.join(LANGS)}, or auto)")
    if sys.platform != "darwin" or platform.machine() != "arm64":
        sys.exit("cohere-transcribe-mlx needs a Mac with Apple silicon")
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found (brew install ffmpeg)")
    if a.timestamps:
        import importlib.util
        if importlib.util.find_spec("mlx_audio") is None:
            sys.exit("--timestamps needs mlx-audio: reinstall with the [timestamps] extra (see the README)")
    audios, failed = {}, []
    try:
        audios.update((i, Audio(f)) for i, f in enumerate(a.files))
        for i in range(min(2, len(a.files))):  # decoding starts before the imports
            if audios[i].exists:
                audios[i].start(PREFETCH_CAP)
        global mx, nn, np, TOK, WIN, FB, EPS, THETA, EOS, DITHER, REPO, ENC_LAYERS, DEC_LAYERS
        import json
        import mlx.core as mx
        import mlx.nn as nn
        import numpy as np
        from tokenizers import Tokenizer

        if a.nano:
            REPO = NANO
        need = ["config.json", "tokenizer.json", "model.safetensors"]
        path = model_dir(need + ["alignment_tokenizer/tokenizer.json"] if a.timestamps else need, a.model)
        cfg = json.load(open(os.path.join(path, "config.json")))
        EPS = cfg["encoder_config"]["rms_norm_eps"]
        THETA = cfg["encoder_config"]["rope_parameters"]["rope_theta"]
        EOS = cfg["eos_token_id"]
        ENC_LAYERS = cfg["encoder_config"]["num_hidden_layers"]
        DEC_LAYERS = cfg["decoder_config"]["num_hidden_layers"]
        pc = os.path.join(path, "processor_config.json")
        DITHER = json.load(open(pc)).get("feature_extractor", {}).get("dither", 1e-5) if os.path.exists(pc) else 1e-5
        WIN, FB = frontend_constants()
        TOK = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
        W = Weights(path)
        language = None if a.language == "auto" else a.language
        tag = f"<|startofcontext|><|startoftranscript|><|pnc|><|{a.transcript_mode}|><|{language or 'unklang'}|>"
        prompt = [cfg["decoder_start_token_id"]] + TOK.encode(tag, add_special_tokens=False).ids
        budget = min(1024, cfg["decoder_config"].get("max_position_embeddings", 4096) - len(prompt))
        aligner = Aligner(path) if a.timestamps else None

        def emit(i, text, words, warning, error):
            for msg in (warning, error):
                if msg:
                    print(msg, file=sys.stderr, flush=True)
            if error:
                failed.append(a.files[i])
                return
            if len(a.files) > 1:
                print(f"== {a.files[i]}")
            print(text)
            for w in words or ():
                print(f"[{w['start']:8.2f} - {w['end']:8.2f}] {w['word'].strip()}")
            sys.stdout.flush()

        transcribe(W, a.files, audios, prompt, budget, language, aligner, emit)
    except BrokenPipeError:  # e.g. piped into head
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
    finally:
        for audio in audios.values():
            try:
                audio.close()
            except Exception:
                pass
    if failed:
        sys.exit(f"{len(failed)} of {len(a.files)} files failed")


if __name__ == "__main__":
    main()
