# Production hardening spec: cache-aware streaming, GPU batching, and scale

Author: `asr-architect` | Handoff target: `python-coder` | Date: 2026-12-27.
Scope: `app/` only. `quan_transcribe/` stays the immutable parity oracle.
Rules touched: `docs/rules/engine.md`, `docs/rules/asr.md` (new contracts recorded there).

## 0. Conclusion

The engine's shape is right (one model owner, priority queues, bounded shed); what is
missing for production is (1) the streaming compute model — windowed recompute burns
10x the frames a cache-aware step needs and does not batch its finals, (2) the GPU
path — `length_buckets` is on with no `torch.compile`/CUDA Graphs to consume it, the
live batch does one D2H argmax per step, and the KenLM pool is unbounded, and (3) the
concurrency surface — the Silero VAD has a global lock and a 4-session pool that
corrupts state above four WebSockets, uploads have no ffmpeg timeout, and live
diarization never clusters. This spec fixes all three in three phases: P0 (safety and
hot bottlenecks, no model change), P1 (GPU speed and cache-aware streaming), P2
(production features and scale). Every task below carries exact file paths, budgets,
failure modes, and a parity threshold.

## 1. Method and sources

Read in-repo (all under this repo, 2026-12-27):

- `app/engine.py` (LiveSession, LiveStream, `_window_texts`, `_log_probs`,
  `_run_batch`, `_run_forward`, `iter_stream`), `app/core.py` (EngineCore queues,
  `_run_live_group`, `_pack`, `_cpu_pool`), `app/vad.py` (`_SileroBackend`,
  `StreamVAD`), `app/config.py` (`auto_tune`, `Settings`), `app/server.py`
  (WebSocket route, `_InflightLimiter`, lifespan), `app/audio.py`
  (`_decode_with_ffmpeg`, `pad_for_decode`), `app/diarize.py` (`OnnxDiarizer`).
- `quan_transcribe/model.py` (QuanCTC: `pos_conv` kernel 15, 6 reader blocks,
  chunked attention), `quan_transcribe/transcriber.py` (`_forward`, `_run`,
  `decode_units`), `quan_transcribe/live.py` (reference windowed session),
  `quan_transcribe/lm.py` (KenLM prefix beam), `quan_transcribe/features.py` (LogMel).
- Prior research: `docs/research/vllm-embedding-gemma2.md` (encoder contract,
  receptive field, short-file pad), `docs/research/production-cpu-gpu.md` (measured
  window parity), `docs/research/engine-rebuild.md` (vLLM mapping),
  `docs/research/sglang.md` (overlap scheduler), `docs/research/asr-serving.md`.

External systems studied (2026-12-27, URLs in §3):

- NVIDIA NeMo / Riva cache-aware streaming FastConformer (arXiv 2312.17279,
  Nemotron Speech ASR blog, NeMo docs).
- WhisperLiveKit / whisper_streaming LocalAgreement and SimulStreaming.
- WeNet U2++ / FunASR (two-pass and chunk-cache streaming).
- k2 / sherpa-onnx (stateful streaming encoder export, C++ CTC decoders).
- T-one (streaming CTC telephony pipeline: AM + phrase-boundary detector + decoder).
- TEN-VAD and LiveKit turn detection.
- PyTorch 2.x: `torch.nn.attention.varlen_attn` (RFC #171814), nested tensors with
  SDPA, `torch.compile(mode="reduce-overhead")` + CUDA Graphs, fixed-shape buckets.
- OpenAI Realtime API (`/v1/realtime`: `session.update`,
  `input_audio_buffer.append/commit`, server VAD events).
- Ecosystem lists: awesome-local-voice-ai / awesome-voice-agents (LiveKit Agents,
  Nemotron streaming, whisper.cpp serving).

## 2. Audit findings (quantified, with file:line evidence)

### 2.1 Streaming compute: windowed recompute vs cache-aware

**Current.** `LiveSession` decodes a window of `left + 2` chunks every step
(`app/engine.py:290-295`, `_window`). With the checkpoint default `left_chunks=8`
that is 10 chunks = 120 encoder frames = 4.8 s of audio recomputed per 0.48 s step.
Every frame is encoded about 10 times over its lifetime (once per step it sits in a
window). The receptive-field analysis (`docs/research/vllm-embedding-gemma2.md` §2)
puts the exact field at 158 left frames (14 chunks + self = 15 chunks, 7.2 s); the
practical 10-chunk window covers the reader `pos_conv` halo except its last 2 frames
(80 ms) and truncates the encoder conv tail for the oldest attended chunk. Measured
parity (`docs/research/production-cpu-gpu.md` §1): the 10-chunk window matches the
full decode's newest-chunk argmax at 1.0000, so the truncation is harmless for the
text the live path emits.

**Cost of the window.** Per step the model runs the full encoder (12 Conformer
layers, hidden 1024) + reader (6 blocks, d 768) over 120 frames. A cache-aware step
runs it over 12 frames plus cache updates. That is the 10x compute factor; at high
concurrency it is the latency-drift cliff NVIDIA describes for buffered inference
(Nemotron blog: 3x more concurrent streams at flat latency once caching removes the
recompute).

**Cache-aware design for this model** (no change to `quan_transcribe/`; the cache
plumbing lives in a new `app/` wrapper around `QuanCTC`):

| Cache | Shape per session | Bytes (FP32) |
|---|---|---|
| Conformer depthwise-conv state (12 layers x 4 frames x 1024) | 12x4x1024 | 196,608 |
| Conformer attention K/V (12 layers x 12 left frames x 1024 x 2) | 12x12x1024x2 | 1,179,648 |
| Reader `pos_conv` state (14 frames x 768) | 14x768 | 43,008 |
| Reader attention K/V (6 blocks x 96 left frames x 768 x 2) | 6x96x768x2 | 3,538,944 |
| **Total (full cache)** | | **4,958,208 = 4.73 MiB** |

Correction: the earlier note in `docs/research/vllm-embedding-gemma2.md` §2b said
"about 1.6 MB per session". The exact sum is 4.73 MiB FP32 (2.36 MiB BF16). The
1.6 MB figure matches neither; the closest real design is the hybrid below.

**Hybrid (recommended first step): cache the encoder only.** The encoder is the
expensive part (12 layers x 1024). Cache its conv state and K/V (1.31 MiB) plus the
post-layer-mix hidden states for the last 10 chunks (120 x 1024 x 4 = 0.47 MiB), and
recompute the cheap reader (6 x 768) over the 10-chunk window each step.

| Cache | Bytes (FP32) |
|---|---|
| Conformer conv + K/V | 1,376,256 |
| Post-mix hidden store (120 x 1024) | 491,520 |
| **Total (hybrid)** | **1,867,776 = 1.78 MiB** |

At 64 concurrent sessions: full cache 303 MiB, hybrid 114 MiB. Both fit a 24 GB GPU
next to the ~0.92 GB of weights and the bulk activation budget (§4.4).

**Parity threshold.** The cache is exact when it covers the receptive field, so the
bar is exactness, not approximation:

- newest-chunk text: exact string match on >= 99.9% of steps over the sample set;
- newest-chunk argmax agreement: 1.000 (the measured window parity already hits this);
- final full-context text: byte-identical to the windowed path's final (both decode
  `head + tail` with full context);
- WER delta vs the windowed path on `samples/`: <= 0.1%.

**Decision.** P1 ships the hybrid encoder cache behind `STREAM_CACHE=hybrid`
(default `windowed` until parity passes on GPU). Full cache is the end state when a
single-stream latency budget under 200 ms/step is required; the hybrid already cuts
the per-step encoder work 10x.

### 2.2 GPU execution and batching

**(a) The `length_buckets` paradox.** `auto_tune` turns on
`length_buckets=(1,2,4,8,15,30)` for CUDA (`app/config.py:276-279`) and `_pack`
pads pieces to buckets (`app/core.py:868-896`), but nothing consumes the buckets:
there is no `torch.compile` and no CUDA Graph anywhere in `app/` (verified by grep).
Fixed buckets without a compiled graph are pure padding waste — a 1.1 s piece padded
to 2 s burns 82% extra compute — with zero recompile benefit. Two coherent
resolutions, one per phase:

- **P0:** buckets off by default (`LENGTH_BUCKETS` unset => `None`); they come back
  only when `TORCH_COMPILE=1`.
- **P1:** `torch.compile(model, dynamic=False, mode="reduce-overhead")` warmed per
  bucket, so each bucket gets one CUDA Graph and zero recompiles after warmup. The
  alternative is unpadding: `torch.nn.attention.varlen_attn` / nested-tensor SDPA for
  the reader attention and `flash_attn_varlen_func` where available, which removes
  padding waste but is incompatible with CUDA Graphs (fixed shapes). Decide by
  benchmark (§4.6): buckets+graphs win when the length distribution is concentrated
  (telephony: most pieces < 8 s); varlen wins when lengths are spread and throughput
  dominates. The reader is our code path and can be wrapped in `app/`; the encoder
  attention lives inside transformers' `gemma4_audio`, so varlen there means a
  wrapped forward, not an edit of `quan_transcribe/`.

**(b) D2H argmax per live step.** `_run_live_group` calls `_split_logits` per step
(`app/core.py:728-735`), and `_window_texts` does
`logits[index, :n].argmax(-1).detach().cpu().numpy()` per piece
(`app/engine.py:92-100`). A batch of N live steps therefore costs N argmax kernels,
N D2H copies, and N stream synchronizations. Fix: one batched argmax over the whole
`(N, T, V)` logits on the GPU, one `.detach().cpu().numpy()` for the batch, then
slice per piece on the CPU. New interface `split_window_batch` (§4.3). Saves N-1 syncs
per live batch; at N=8 and a 5 ms sync cost that is ~35 ms of model-thread time per
batch returned to the scheduler.

**(c) `_final()` tail-latency spike.** Hard-cut and endpoint finals are full-context
decodes that run on the model thread inside the commit loop
(`app/core.py:737-749`, `app/engine.py:326-339`). A 30 s hard cut is one full forward
plus, with a LM, a CPU beam search; while it runs, the rest of the live batch waits
and new realtime steps queue behind it. Fix: split the commit. The partial commit (no
model call) resolves the live batch immediately; finals are collected and run as one
batched full-context forward per signature (they all share
`(streaming=False, left=None, decoder, beam_width)`), then settle their sessions. The
live batch returns in one window forward's time; finals return in one final forward's
time, batched across sessions.

**(d) Pinned memory and warmup.** `QuanTranscribe._forward` does `wav.to(device)` —
a pageable H2D copy that stalls the stream (`quan_transcribe/transcriber.py:250`).
For the live path (small, frequent: 10 chunks = 76,800 samples = 300 KB) an
engine-owned pinned staging buffer with `non_blocking=True` removes the copy stall.
Bulk pieces are large (up to `batch_seconds` = 600 s = 38.4 MB); pin only the live
path and keep bulk pageable. Warmup must cover every shape the graph will see: one
forward per length bucket plus one live-window shape, at startup, so the first real
request does not pay compile/capture cost.

### 2.3 CPU / RAM / concurrency

**(a) KenLM pool: unbounded queue holds `log_probs`.** `_cpu_pool` is a
`ThreadPoolExecutor(max_workers=2)` with an unbounded queue (`app/core.py:827-834`).
Each deferred call holds a view into the batch's log-probs
(`app/engine.py:833-843`); `_log_probs` returns the full `(B, T, V)` numpy array
(`app/engine.py:103-114`). A 30 s piece is 750 frames x 21,031 units x 4 B = 63.0 MB
of log-probs; a batch of 8 holds 504 MB until the last beam finishes. Under a burst,
k batches in flight hold k x 504 MB — the OOM path. Fix: bound the pool with a
semaphore (`DEFERRED_POOL_MAX_INFLIGHT`, default 4 batches); the model thread waits
on the semaphore before launching the next LM batch, which is honest backpressure
(the CPU decode is the bottleneck, so the GPU should wait). Free each piece's slice
as its beam finishes.

**(b) GIL.** The beam search loop in `quan_transcribe/lm.py` is Python per-frame dict
work; two worker threads mostly serialize on the GIL. Options, in order of effort:
`pyctcdecode` (C++ CTC beam with KenLM, releases the GIL, drop-in shape), k2 (C++/
CUDA CTC prefix beam), or a ProcessPool (avoids the GIL but pays 63 MB/piece IPC
unless shared memory is used). Parity bar: the replacement must reproduce
`KenLMDecoder.decode`'s unit sequence on >= 99% of sample utterances, else WER delta
<= 0.5%. P1 decides by benchmark; P0 keeps the Python decoder.

**(c) Silero VAD: global lock and the 4-session pool bug.**
`_SileroBackend.probabilities` holds `self._lock` for the whole file
(`app/vad.py:210-230`), so concurrent uploads serialize their VAD: a 90 s file at
~1% realtime holds the lock ~0.9 s and blocks every other file. Fix: acquire a pooled
session per call (the pool already exists for live streams), reset, run, release.
Separately, `_pool_size = 4` (`app/vad.py:103`): above four WebSockets,
`acquire_session` hands out the shared `self._model` as a last resort
(`app/vad.py:198`), and two streams then interleave frames through one carried state
— wrong probabilities, not just contention. Fix: pool size from
`VAD_POOL_SIZE` (default `max(4, MAX_WS_SESSIONS)`), grow on demand, and when
exhausted degrade the new stream to the energy backend instead of sharing state.

**(d) TEN-VAD as a backend.** TEN VAD is a lightweight streaming VAD (~1 ms/frame on
CPU, 16 ms frames) that beats Silero on noisy telephony and detects longer continuous
speech with fewer false segments (LiveKit plugin benchmark). It fits the existing
`StreamVAD`/`VAD` interface. P1 adds `VAD_BACKEND=ten|silero|energy`; parity bar:
region IoU >= 0.95 vs Silero on `samples/`, endpoint timing within 50 ms.

**(e) WebSocket concurrency, drain, ffmpeg timeout.** `_active_websockets` is counted
but never capped (`app/server.py:76,1017`); shutdown drains the engine but never
closes live sockets (`app/server.py:182-188`); `_decode_with_ffmpeg` runs
`subprocess.run` with no timeout (`app/audio.py:109-132`), so a malformed file can
hold a threadpool thread forever. Fixes: `MAX_WS_SESSIONS` (default 32) refuses over
cap with `server_busy` before `session.created`; lifespan sets a shutdown flag, sends
`session.closing`, and waits `SHUTDOWN_DRAIN_SECONDS` for streams to finish;
`FFMPEG_TIMEOUT_S` (default 60) kills the process and raises `AudioDecodeError`.

**(f) Live diarization never clusters.** `OnnxDiarizer.identify` always returns
`SPEAKER_00` (`app/diarize.py:143-149`): every live final gets the same label. Fix:
per-session centroid state owned by `LiveStream` (bounded by `max_speakers`, cosine
threshold 0.5, same rule as `assign`), updated per final utterance. P2.

### 2.4 Algorithms and production standards

**(a) Vietnamese partial stability across chunk boundaries.** Each step re-decodes
the window and the newest chunk's text can change, so a tone mark or a syllable split
across the chunk boundary makes the partial flicker. WhisperLiveKit's LocalAgreement
commits a word only when successive decodes agree. Adaptation that keeps 100% native
output: the partial may only be withheld or extended, never edited; a word is
committed to the stable prefix when two successive steps agree on it; the final is
always the full-context decode, so the contract's exactness is untouched. Measure:
partial edit distance across steps on `samples/`; target no committed word ever
disappears (monotonic-prefix property).

**(b) Word-level timestamps.** One encoder frame is 40 ms. `greedy_decode` already
collapses repeats; extend the live path's argmax walk to record each unit's frame
span, and map units to words at the `▁` boundary. 40 ms granularity is the floor;
interpolate inside a frame only if a client asks for ms precision. Feasible with no
model change.

**(c) OpenAI `/v1/realtime`.** The existing WebSocket already has the right shape
(binary audio in, JSON events out, control text). A compatibility layer maps
`session.update`, `input_audio_buffer.append` (base64 PCM16),
`input_audio_buffer.commit`, and emits `input_audio_buffer.speech_started/stopped`
and `conversation.item.input_audio_transcription.completed`. Feasible; effort is the
event mapping, not the engine. P2.

**(d) Observability.** `/metrics` today exposes counters and a p50/p95 latency ring
(`app/core.py:939-958`). Missing for production: TTFT (first partial after utterance
onset), RTFx (audio seconds / wall seconds), queue-wait histogram (enqueued to
dispatch), stage latency (prepare / forward / split / commit / final), batch-size
distribution, shed and compile-fallback counters. P0 adds the queue-wait histogram
and stage timers (they are needed to verify the P0 fixes); P2 completes the suite.

**(e) Benchmarks and soak.** No load harness exists (`scripts/` has parity and smoke
only). Needed: 1/8/32/64 concurrent WebSocket streams plus mixed bulk, reporting
TTFT p50/p95, RTFx, queue-wait p95, shed count; and a 24 h soak at 32 streams with
RSS and open-fd tracking. P2 ships `scripts/benchmark.py` and `scripts/soak.py`.

## 3. Cross-reference: what transfers, what does not

| System | What transfers | What does not |
|---|---|---|
| NeMo/Riva cache-aware FastConformer | Encoder state cache per layer (conv + K/V), exact streaming==offline parity, 3x concurrency at flat latency, runtime latency modes | RNNT decoder, 8x downsampling (this model subsamples 4x), multi-look-ahead training |
| WhisperLiveKit LocalAgreement | Commit-when-agreed partial rule; buffer/commit UX maps to partial/final events | n-best hypothesis buffers (CTC has one best path per step) |
| WeNet U2++ / FunASR | Two-pass = streaming partial + full-context final (already have); dynamic chunk masking = `left_chunks` knob | AED/attention decoder second pass (CTC only) |
| k2 / sherpa-onnx | Stateful encoder export shape (cache tensors as graph I/O); C++ CTC prefix beam as GIL-free decoder | Transducer joiner; ONNX export barrier (this server runs torch natively) |
| T-one telephony | Separate phrase-boundary detector from VAD; AM/decoder split (matches `_Deferred`); telephony noise handling | Russian LM, 8k telephony front-end specifics |
| TEN-VAD / LiveKit turn detector | Selectable streaming VAD backend; text-based EOU as a future endpoint signal | Their VAD's fixed 16 ms frame (Silero's 32 ms windows stay) |
| PyTorch 2.x varlen / nested / compile | `varlen_attn` unpadding for the reader; `torch.compile(dynamic=False)` + CUDA Graphs per bucket; nested-tensor SDPA | Nested tensors inside the HF encoder (transformers-internal, would need a wrapped forward) |
| OpenAI `/v1/realtime` | Event names and session control plane as a compatibility layer | Speech-to-speech output (this server is STT only) |
| vLLM / SGLang (prior research) | One owner, priority, bounded shed, overlap scheduler | KV cache, prefix caching, token-level batching |

## 4. Implementation spec

### 4.1 Goal & Non-goals

**Goal.** Make the server production-ready at 64 concurrent WebSocket streams and
mixed bulk load, with: bounded memory on every path, one D2H sync per live batch,
finals that never stall a live batch, a VAD that scales past four sessions, and a
measured path from windowed recompute to cache-aware streaming.

**Non-goals.**

- No change to `quan_transcribe/` (parity oracle, stays excluded from ruff).
- No punctuation/capitalization/ITN stage (native output contract).
- No KV-cache-style token scheduling; CTC has one forward per piece.
- No speech-to-speech output; STT only.
- No new serving process; one process, one model thread, as today.

### 4.2 Invariants preserved

1. **Native output.** The model's raw transcript reaches HTTP, SSE, and WebSocket
   clients byte-for-byte. Partial stabilization may withhold or extend a partial; it
   never edits characters. Finals are always full-context decodes.
2. **One model owner.** Only `EngineCore` touches PyTorch weights and CUDA state.
   The cache-aware wrapper, the pinned buffers, and the compile wrapper all live
   behind the core's `run_forward`/`run_batch` callables.
3. **Non-blocking event loop.** Decode, resample, VAD, diarization, and model calls
   stay off the `asyncio` loop.
4. **Bounded backpressure.** Every new queue (finals, deferred LM pool, VAD session
   pool, WebSocket sessions) is bounded and sheds with `503` + `Retry-After` or a
   typed error, never unbounded growth.
5. **Cut-point lockstep.** `app/audio.py::split_with_offsets` mirrors
   `quan_transcribe/audio.py::split_quiet` cut-for-cut; padding stays at the decode
   boundary (`pad_for_decode`).
6. **Protocol boundary.** The `Transcriber` protocol keeps tests GPU-free; every new
   path has a fake-double test.

### 4.3 Exact interfaces & file paths

**P0 — safety and hot bottlenecks.**

- `app/engine.py`
  - New `split_window_batch(logits, lens, chunk_frames, decode_units) ->
    list[list[str]]`: one batched `argmax(-1)` over the whole `(N, T, V)` tensor, one
    `.detach().cpu().numpy()`, then per-piece chunk slicing and `_greedy_ids`. Keeps
    `_window_texts` for the single-session path (`LiveSession._decode_window`).
  - `LiveSession.commit` no longer calls `_final` inline. It returns
    `(finals_pending, partial)` where `finals_pending` is a list of
    `(wav, slot)` pairs; the caller decodes them.
  - New `LiveSession.final_text(wav) -> str` (the old `_final`, public).
- `app/core.py`
  - `EngineCore.__init__` gains `split_logits_batch` (replaces `split_logits` for
    the live path) and `deferred_pool_workers` / `deferred_pool_max_inflight`.
  - `_run_live_group`: prepare all, one batched `run_forward`, one
    `split_logits_batch`, commit all; collect pending finals into a list.
  - New `_run_finals(finals)`: one batched full-context forward per signature
    (`streaming=False, left=None`), settle each session's final, set `step.result`
    for the partial immediately and deliver finals through the session's event queue.
  - `_cpu_pool`: bounded by `threading.Semaphore(deferred_pool_max_inflight)`;
    `_run_bulk` acquires before launching an LM batch and releases at settle.
  - `stats()` gains `queue_wait_p95_ms`, `finals_pending`, `deferred_inflight`.
- `app/vad.py`
  - `_SileroBackend.probabilities`: acquire a pooled session per call, reset, run,
    release; the global `self._lock` goes away for the offline path.
  - `_SileroBackend._pool_size` from config; `acquire_session` never returns the
    shared model for live use — when the pool is exhausted it raises
    `VadPoolExhausted` and `StreamVAD` falls back to the energy backend.
- `app/config.py`
  - New fields: `max_ws_sessions: int = 32`, `ffmpeg_timeout_s: float = 60.0`,
    `vad_pool_size: int | None = None`, `deferred_pool_workers: int = 2`,
    `deferred_pool_max_inflight: int = 4`.
  - `auto_tune`: `length_buckets` stays `None` unless `TORCH_COMPILE=1`;
    `vad_pool_size` defaults to `max(4, max_ws_sessions)`.
- `app/server.py`
  - WebSocket: refuse over `MAX_WS_SESSIONS` with `server_busy` (close 1013) before
    `session.created`; lifespan sets a shutdown event, sends `session.closing`, and
    waits `SHUTDOWN_DRAIN_SECONDS` for live streams to finish before `engine.close()`.
- `app/audio.py`
  - `_decode_with_ffmpeg`: `subprocess.run(..., timeout=settings.ffmpeg_timeout_s)`;
    on `TimeoutExpired` kill and raise `AudioDecodeError("ffmpeg timed out")`.
- `tests/test_app.py`: one test per fix (below, §4.6).

**P1 — GPU speed and cache-aware streaming.**

- `app/model_fast.py` (new): wraps `QuanCTC` without editing `quan_transcribe/`.
  - `CompiledModel`: `torch.compile(inner, dynamic=False, mode="reduce-overhead")`,
    warmed per bucket; falls back to eager on compile failure (counter + one log).
  - `EncoderCacheModel`: hybrid cache (§2.1). State per session: conv state
    (12x4x1024), K/V (12x12x1024x2), post-mix hidden store (120x1024). Methods:
    `reset()`, `step(wav_chunk) -> hidden_window`, `forward_window()`.
  - Pinned staging buffer for live windows (300 KB), `non_blocking=True` H2D.
- `app/engine.py`: `_start_core` wires `split_logits_batch`, the compile wrapper, and
  the cache model; warmup runs one forward per bucket plus one live-window shape.
- `app/config.py`: `torch_compile: bool = False`, `pinned_live_buffers: bool = True`,
  `stream_cache: "windowed"|"hybrid"|"full" = "windowed"`,
  `vad_backend: "silero"|"ten"|"energy" = "silero"`.
- `app/vad.py`: `TENBackend` implementing the same `probabilities`/session interface.
- KenLM GIL escape: benchmark `pyctcdecode` and k2 against `KenLMDecoder` (§4.6);
  the winner replaces the decoder behind the same `decode(log_probs, beam_width)`
  signature, chosen by `LM_BACKEND=kenlm|pyctcdecode|k2`.

**P2 — production features and scale.**

- `app/engine.py`: word-level timestamps from the frame-level argmax walk (40 ms
  frames); `LiveStream` owns a per-session `SpeakerCluster` for live diarization.
- `app/diarize.py`: `SpeakerCluster` (centroids, cosine threshold 0.5, bounded by
  `max_speakers`); `identify(wav, cluster) -> str`.
- `app/server.py`: `/v1/realtime` compatibility layer over the existing WebSocket
  (`session.update`, `input_audio_buffer.append/commit`,
  `input_audio_buffer.speech_started/stopped`,
  `conversation.item.input_audio_transcription.completed`).
- `app/core.py` + `app/engine.py`: full observability — TTFT, RTFx, stage-latency
  histograms, batch-size distribution, compile-fallback and shed counters.
- `scripts/benchmark.py`, `scripts/soak.py` (new).

### 4.4 Memory & latency budget (concrete numbers)

**VRAM (24 GB class GPU, weights ~0.92 GB FP32):**

| Item | Budget |
|---|---|
| Bulk logits `(B, 750, 21031)` FP32, 8 x 30 s pieces | 504 MB |
| Bulk log-softmax (transient, same shape) | 504 MB |
| Bulk activations (encoder hooks, attention) at `batch_seconds=600` | <= 500 MB |
| Live batch (8 x 10-chunk windows) activations | <= 60 MB |
| Cache-aware sessions, 64 streams | hybrid 114 MB / full 303 MB |
| Pinned live staging (8 x 300 KB) | 2.4 MB |
| **Peak target** | **<= 2.6 GB** (auto_tune already scales `batch_seconds` with free VRAM) |

**RAM (host):**

| Item | Budget |
|---|---|
| KenLM deferred log-probs, bounded at 4 batches x 8 pieces x 63 MB | <= 2.0 GB worst case; typical 8 x 30 s = 504 MB |
| Inflight uploads (`MAX_INFLIGHT_REQUESTS` x `MAX_UPLOAD_MB`) | <= 8 x 200 MB = 1.6 GB |
| VAD sessions (pool 32 x ~2.5 MB ONNX) | <= 80 MB |

**Latency (A100-class GPU, unverified until benchmarked):**

| Metric | Target |
|---|---|
| Live step (gather 5 ms + window forward + split/commit) | p95 <= 40 ms |
| TTFT from utterance onset to first partial | p95 <= 700 ms |
| Final full-context decode (<= 30 s, greedy) | p95 <= 150 ms |
| Final with LM beam (CPU pool) | p95 <= 400 ms |
| Bulk RTFx (audio s / wall s) | >= 50 (RTF <= 0.02) |
| CPU bulk RTF, short calls | <= 0.5 |
| Warmup (all buckets + live shape) | <= 10 s at startup |
| Cache-aware step compute | 1/10 of the windowed step (12 vs 120 frames) |

### 4.5 Failure modes & graceful degradation

| Failure | Behavior |
|---|---|
| Bulk queue full | `EngineBusyError` -> `503` + `Retry-After` (unchanged) |
| Deferred LM pool full | Model thread waits on the semaphore; no new batch launches; no OOM |
| VAD pool exhausted (live) | New stream degrades to the energy backend; logged once |
| WebSocket over `MAX_WS_SESSIONS` | Refused before `session.created`, close 1013 + `server_busy` |
| `torch.compile` fails | Eager fallback, one log line, `compile_fallbacks` counter |
| CUDA OOM in a forward | Halve `batch_seconds`, retry once, then shed the batch |
| ffmpeg hangs or malformed | `FFMPEG_TIMEOUT_S` kills it -> `AudioDecodeError` -> `400` |
| Client disconnect | Queued pieces dropped at dispatch; in-flight piece discarded at settle (unchanged) |
| Shutdown with live streams | `session.closing` sent, drain `SHUTDOWN_DRAIN_SECONDS`, then close |
| Cache model desync (reset missed) | Parity watchdog: every 64th step compares against a windowed recompute; on mismatch, log and fall back to windowed for that session |
| LM backend parity miss | Keep `kenlm`; the new backend stays opt-in until the parity test passes |

### 4.6 Verification & parity test plan

**Unit tests (fake `Transcriber`, no GPU, no network) — `tests/test_app.py`:**

1. `split_window_batch` issues exactly one argmax and one `.cpu()` per live batch
   (assert on a counting fake logits object), and matches `_window_texts` per piece.
2. Live batch resolves before finals: a step with a pending final sets its result
   while the final forward is still running (fake core, ordered events).
3. Finals batch across sessions: two sessions with pending finals produce one
   full-context forward, not two.
4. Deferred pool bound: a 5th in-flight LM batch blocks the model thread; the
   semaphore releases at settle; log-probs slices are freed per piece.
5. Silero offline path: two concurrent `regions()` calls run without the global lock
   (fake backend records lock acquisitions); each gets its own session.
6. VAD pool: 5 streams over a pool of 4 — the 5th gets the energy backend, never the
   shared model; released sessions return to the pool.
7. WebSocket cap: the 33rd connection is refused with `server_busy` before
   `session.created`.
8. ffmpeg timeout: a fake ffmpeg that sleeps past the timeout is killed and raises
   `AudioDecodeError`.
9. Buckets off by default: `auto_tune` leaves `length_buckets` `None` without
   `TORCH_COMPILE=1`; `_pack` pads to the batch max when buckets are off.
10. Native output contract still green across HTTP/SSE/WS after every change.

**GPU parity (`scripts/parity_test.py`, real model, gated):**

- Windowed vs cache-aware: newest-chunk text exact on >= 99.9% of steps, argmax
  agreement 1.000, finals byte-identical, WER delta <= 0.1% on `samples/`.
- Compiled vs eager: argmax agreement >= 99.5%, WER delta <= 0.5%.
- New LM backend vs `KenLMDecoder`: unit-sequence exact on >= 99% of utterances,
  else WER delta <= 0.5%.
- TEN-VAD vs Silero: region IoU >= 0.95, endpoint timing within 50 ms.

**Benchmark (`scripts/benchmark.py`):** 1/8/32/64 concurrent WebSocket streams
(480 ms frames every 0.48 s) plus mixed bulk (10 files of 30-120 s). Report TTFT
p50/p95, RTFx, queue-wait p95, shed count, RSS. Pass bar: 64 streams hold p95 step
<= 40 ms and zero sheds; mixed bulk holds RTFx >= 50.

**Soak (`scripts/soak.py`):** 24 h at 32 streams + mixed bulk. Pass bar: RSS flat
within 5% of the first hour, no fd leak, no tensor growth, shed rate < 0.1%.

## 5. Phases

### P0 — safety and hot bottlenecks (no model change, no new deps)

1. Batched D2H argmax for the live batch (§2.2b, §4.3).
2. Finals split off the live batch path (§2.2c).
3. Bounded KenLM pool + per-piece log-prob free (§2.3a).
4. Silero: per-call session offline, pool-size fix, no shared state (§2.3c).
5. WebSocket cap, graceful drain, ffmpeg timeout (§2.3e).
6. `length_buckets` off by default until `TORCH_COMPILE` (§2.2a).
7. Queue-wait histogram and stage timers in `stats()` (§2.4d, partial).
8. Tests 1-10 above.

Acceptance: gate green (`ruff check`, `ruff format --check`, `pytest`); the 64-stream
benchmark shows no VAD state corruption and no deferred-pool OOM; live batch
latency drops by the N-1 syncs saved.

### P1 — GPU speed and cache-aware streaming

1. `torch.compile` + CUDA Graphs per bucket, or varlen unpadding — decided by
   benchmark (§2.2a).
2. Pinned live buffers + non-blocking H2D; warmup over all buckets and the live
   shape (§2.2d).
3. Hybrid encoder cache behind `STREAM_CACHE=hybrid`, parity-gated (§2.1).
4. TEN-VAD backend option (§2.3d).
5. KenLM GIL escape decided by benchmark (`pyctcdecode` vs k2 vs keep) (§2.3b).

Acceptance: parity tests green at the thresholds in §4.6; 64-stream benchmark holds
p95 step <= 40 ms with the cache on; warmup <= 10 s.

### P2 — production features and scale

1. Word-level timestamps (40 ms frames) (§2.4b).
2. `/v1/realtime` compatibility layer (§2.4c).
3. Per-session live diarization clustering (§2.3f).
4. Full observability suite: TTFT, RTFx, stage histograms, batch distribution
   (§2.4d).
5. `scripts/benchmark.py` + `scripts/soak.py`, 24 h soak green (§2.4e).
6. LocalAgreement partial stabilization, monotonic-prefix property tested (§2.4a).

Acceptance: benchmark and soak pass bars in §4.6; `/v1/realtime` interops with an
OpenAI realtime client; native output contract unchanged.

## 6. Handoff notes for `python-coder`

- Implement in phase order; each phase lands with its tests and the gate green.
- The cache wrapper, compile wrapper, and pinned buffers all sit behind the core's
  injected callables (`run_forward`, `run_batch`, `split_logits_batch`), so
  `EngineCore` stays model-agnostic and the fake-`Transcriber` tests keep working.
- `quan_transcribe/` is never edited, linted, or reformatted. Parity is measured
  against it, not against the wrapped model.
- New env knobs follow the existing `auto_tune` contract: explicit env wins, unset
  is derived, the effective config is logged once at startup.
- `docs/rules/engine.md` and `docs/rules/asr.md` already carry a "Planned hardening"
  / "Planned contracts" section pointing at this spec. When a phase ships, move its
  contracts out of the planned section into the live rules and delete the shipped
  bullet; never leave a shipped contract sitting in the planned section.