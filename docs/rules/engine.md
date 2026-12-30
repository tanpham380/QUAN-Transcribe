# Engine rules (`EngineCore`)

The engine is the heart of the Python ASR server: one worker (`EngineCore` in `app/core.py`) owns the PyTorch model, and everything else submits work and awaits. Read this before changing `app/core.py`, `app/engine.py`, or any batching/streaming algorithm.

## Invariants

1. **One owner of the model.** Only `EngineCore` touches PyTorch weights, CUDA streams, and shared forward buffers. Request handlers submit work and await futures. Never call the model from an `asyncio` handler or hold a lock across a whole forward pass.
2. **Backpressure is a feature.** Queues and inflight uploads are bounded. When full, raise `EngineBusyError` → HTTP `503` + `Retry-After`. Never "fix" a `503` by making queues unbounded.
3. **Interactive preempts bulk at sub-batch granularity.** Between sub-batches `EngineCore` checks for interactive jobs and puts remaining bulk pieces back at the queue head. At least one sub-batch always runs per iteration so bulk work cannot starve into livelock.
4. **Non-blocking event loop.** Audio decode, resampling, VAD, and diarization run off the `asyncio` event loop.

## Priority classes

Four kinds of work, in strict dispatch order:

- **interactive callables** — one callable (a session flush, a warmup, a short
  pre-session flush). Run immediately, never delayed to batch.
- **realtime** — a WebSocket microphone live window step. Runs before every
  other class; a 0.48 s step never queues behind a file.
- **stream_replay** — an SSE file-replay live window step (`iter_stream`). A
  ten-minute file emits ~1.250 steps; keeping them below realtime stops one
  file from starving a live microphone.
- **bulk** — file transcription pieces. Gathered for up to `WINDOW_MS` (and
  `MAX_REQUESTS` callers) before snapshotting.

Inside a decode signature group, bulk pieces order by `(priority, length)`.
Priority never splits a batch and never enters the decode signature.

## Live window batching

Concurrent realtime (or replay) steps that share a decode signature are gathered
for up to `INTERACTIVE_WINDOW_MS` (default 5 ms, `0` disables) into one batched
forward pass of `batch = N`, then the logits are split back per `LiveSession`.
The step is split into `LiveSession.prepare` (buffer + hard cut, no model call)
and `commit` (freeze + endpoint) so the scheduler can batch the forwards. A
single microphone pays the gather window as added latency; batching only pays
off with several concurrent streams. Flush and warmup stay plain interactive
callables and are never batched.

## CPU/GPU overlap for the KenLM decoder

On the bulk path with `use_lm=True`, the model thread runs the GPU forward, the
log-softmax, and the device-to-host copy of the log-probs, then hands the
per-piece `decoder.decode(...)` beam search to a small worker pool
(`EngineCore._cpu_pool`). The next forward pass starts while the CPU decode is
still running; the `BulkSubmission` settles when the last piece's beam search
finishes. Greedy (`use_lm=False`) keeps its argmax on the GPU and one D2H copy,
unchanged.

## Decode signature

`(use_lm, beam_width, language)` is everything that changes how a piece decodes. Pieces coalesce into one forward pass only when their signatures match. Add any new decode-altering knob here. The OpenAI `prompt` is **not** part of the signature: it only changes the CPU beam decode (bias words), so pieces with different prompts still share one GPU forward batch and each piece's `decode_one` closure carries its own bias set.

## Packing, length bucketing, and preemption

- Budget: `min(batch_seconds, subbatch_seconds) * sample_rate` samples.
- Sort pieces by length ascending; admit a piece while `max_len * (len(batch) + 1) <= budget`.
- `subbatch_seconds` splits long files into preemptable launches so a 10-minute upload never stalls a live microphone stream.
- Fixed length buckets (`LENGTH_BUCKETS`, e.g. `1,2,4,8,15,30` seconds) are optional and off by default; `auto_tune` turns them on for CUDA. Each piece is padded up to its bucket so the forward shape is stable for `torch.compile` / CUDA Graphs. Bucketing pads the decoded audio only; the reported timestamps keep the original span.

## Backpressure details

- `MAX_QUEUE` bounds queued bulk pieces; `MAX_INTERACTIVE` bounds interactive jobs; `MAX_INFLIGHT_REQUESTS` bounds accepted uploads in RAM.
- Over cap: `EngineBusyError` → `503` + `Retry-After` (derived from queued audio seconds over recent drain rate, clamped to `1..30` s).
- Oversized escape: a single job larger than the cap still enters when the queue is empty, preventing permanent failure.
- Cancellation: client disconnect (`asyncio.CancelledError`) drops queued pieces immediately; an in-flight piece is discarded at settle.
- Shutdown: `EngineCore.stop()` drains for `SHUTDOWN_DRAIN_SECONDS` (default 5 s) before failing remaining waiters with `EngineBusyError`.

## Windowed streaming and the freeze rule

The live session (`app/engine.py`) decodes in causal windows (`attention_context_right = 0`): `left + 2` chunks (new chunk + left context + one chunk of reader conv halo; for `VieGem-ASR`, `chunk = 480 ms` / 7680 samples). A chunk freezes when it leaves the window; its audio **and its text** move to the session head. The partial is the whole utterance so far — frozen head text plus the live window's text — so a chunk's words are never lost when the window slides past it (the old `partial = texts[-1]` dropped chunk 0). On endpoint, hard-cut, or flush, the session re-decodes `head + unfrozen tail` with full context.

- The streaming VAD latches `has_speech` and counts `silence_s` monotonically; it never releases the latch on a short pause. The `LiveSession` latches `_utterance_has_speech` for the whole utterance, and the buffer trims only while no speech has been seen yet — never mid-sentence. The trim always keeps a whole number of chunks (`2 * chunk`), so the window geometry never shifts.
- `LiveStream.flush()` pushes any sub-step tail into the session before flushing, preserving any final emitted during that step. `flush()` is terminal (`_closed = True`); `commit()` runs the same decode path but keeps the stream open, so a second `input_audio_buffer.commit` on the same WebSocket starts the next turn instead of raising `the stream is closed`.
- `LiveStream.clear()` backs `input_audio_buffer.clear`: it drops `_pending`, resets the session's window and VAD state, and the next `commit` sees only audio appended after the clear.
- `LiveStream.update_config()` applies negotiated turn detection to this stream only: endpoint patience and streaming VAD thresholds land on this stream's `LiveSession`, and `manual_commit=True` (from `turn_detection: null`) skips the endpoint branch so only `commit` finalises. Neither ever touches `engine.settings` or another stream's session.
- Pre-session short flushes run interactively under the caller's context.

## Per-request and per-session config isolation (Stage 2)

- HTTP `chunking_strategy` (`server_vad`) becomes a fresh `VadConfig` for that request only, passed as `transcribe_job(..., vad_override=...)`. The engine borrows the pooled stateful VAD session and never mutates `self._vad.config` or `settings`, so two concurrent requests with different strategies stay isolated and the deployment defaults never move.
- Each `/v1/realtime` connection builds its own `RealtimeSessionConfig` at `session.created` and replaces (never mutates) it on `session.update`, so two sessions negotiating different configs cannot see each other's values. The negotiated `turn_detection` becomes a per-session `VadConfig` via `new_live_session(..., vad_config=...)`; a session that negotiated nothing still gets a `StreamVAD` so the adaptive pipeline runs.
- Model geometry (`sample_rate`, `frame_rate`, `chunk_frames`, `max_left_chunks`) is read only from the checkpoint's `config.json` and is never a request field or a wire parameter.

## Leading-word dropout prevention

Five dynamic algorithms keep the first word of an utterance ("ok", "alo", a call opening) from being lost. They read the audio or the checkpoint; the one fixed value is the rescue floor below.

1. **Adaptive lead-in & noise-matched pad** (`app/audio.py`, `app/engine.py`). `pad_for_decode` measures a piece's own leading silence and noise floor, then pads **every** independent piece — head (`start == 0`) or after a VAD cut (`start > 0`) — with the missing left context up to one encoder chunk, filled with the piece's measured noise so there is no zero step. The pad sigma is clamped to `1e-3` (a speech-only clip's quietest quarter is still speech, not background) and a digital-silent piece (`sigma < 1e-6`) gets pure zeros. The lead-in length comes from the checkpoint's `config.json` (`chunk_frames / frame_rate`), not a constant. The live session gets the same treatment: `LiveSession.forward_window` prepends one noise-matched chunk to the forward input when speech starts right at `t = 0`, and `commit` slices that chunk's text off before freezing, so the frozen head stays clean. `_attach_words` subtracts the added `lead_samples` and clamps every word span into the piece's own `[start, end]`, so no timestamp is ever negative.
2. **SNR-adaptive VAD & dynamic onset lookback** (`app/vad.py`). The noise floor maps to dBFS and lifts `th_on` smoothly from the base threshold (clean room, ≤ -55 dBFS) to +0.15 (noisy telephony, ≥ -20 dBFS), clamped to `[0.25, 0.85]`. `th_off` is real hysteresis: a running probability noise floor (`p_floor`, EMA clamped `[0, 0.30]`) or `th_on * negative_ratio`, whichever is higher. Frames inside `[th_off, th_on)` hold the current state in both `_probs_to_regions` and `StreamVAD.process_frame`; trailing silence counts only after the utterance latched, so `silence_s` stays `0.0` before the first speech. The short-run peak gate is adaptive (`max(th_on + 0.10, 0.60)` capped by `peak_gate`), so a real 64 ms "alo" peaking at 0.68 survives. The click gate compares a short run's peak energy against the true-silence background (the 10th-percentile window energy × 2), not the median noise floor: on a short quiet piece the piece's own speech lifts the median floor, and a rigid `floor × 4` test would drop that real "alo". Each region's head rolls back to the last frame at or below that same background, bounded by `preroll_ms`, so the head reaches the utterance onset instead of stopping at the first frame that dips to the inflated median floor.
3. **Adaptive multi-signal endpointer & utterance LocalAgreement** (`app/engine.py`). The endpoint combines trailing silence against an adaptive patience (longest for the first one or two words, fading as the sentence grows, plus 0.4 windows when the last word is a Vietnamese continuation word like "ok", "cho", "nhưng") with the CTC blank tail and hypothesis stability. The energy quiet-tail fallback measures the buffer's own quiet-energy floor instead of a fixed `1e-4`. LocalAgreement-2 runs on the accumulated whole-utterance string, so a committed word never disappears across chunk boundaries.
4. **Confidence-gated LM decoding** (`app/engine.py`, `quan_transcribe/` untouched). The gate fires only on a true BOS deletion: the beam dropped the first greedy word and kept the rest (or dropped everything for a one-word greedy read). It then retries the beam with `alpha` halved and capped at `0.2` — a per-call argument, so the immutable C++ LM state is shared and pool threads never race — instead of discarding the LM for the whole piece. The rescue uses an absolute CTC-confidence floor (`LEAD_RESUME_FLOOR = 0.30`), not a comparison against the piece's non-blank mean: a loud main voice inflates that mean, so the old relative gate let KenLM delete a quiet but real "alo" while the greedy words kept it. When the retry still drops the word, the greedy CTC read wins, so `text` and the word list never disagree on the opening word. A benign spelling substitution leaves the beam result standing.
5. **Anti-hallucination gate & confidence stats** (`app/engine.py`, `app/formats.py`). A piece whose peak RMS is below digital-speech level, whose blank-frame fraction exceeds 0.95, and whose mean non-blank log-prob is very negative is noise, not speech: its text is dropped. `verbose_json` renders each segment's real `avg_logprob` and `no_speech_prob` from the piece's logits instead of hardcoded zeros.

## Stage 4: architecture-specific algorithms

- **Cache-aware hybrid streaming forward** (`app/accel.py`, opt-in `STREAM_CACHE=hybrid`). `CachedGemma4Encoder` runs only the new 480 ms chunk per live step against per-session cache state in `HybridEncoderCache`: a mel tail for exact frame continuity, `(12, 4, 1024)` conformer conv history, `(12, 12, 1024, 2)` attention K/V, and a `(left_chunks + 2) * chunk_frames` post-`layer_mix` hidden ring the Reader consumes. It is exact when the cache covers the receptive field and falls back to the windowed forward whenever `asr.model` is a fake double or lacks the `gemma4_audio` modules (`supported is False`). The default stays `windowed` until the GPU parity gate (`scripts/parity_stream.py`) confirms it. Budget: under 2 MiB FP32 per session; `reset()` on endpoint, hard cut, trim, `clear()`, and close.
- **EWMA adaptive scheduler** (`app/adaptive.py`). `AdaptiveBatchController` observes finished bulk batches (pure waiting `queued_pieces`, not active + queued) and adapts two budgets within safe bounds, only when the operator did not pin them: the coalescing gather window shrinks toward 2 ms when idle and expands toward `microbatch_max_wait_ms` under bulk traffic; the fair-share subbatch budget shrinks toward a 10 s floor under live contention and expands back when idle. A hysteresis band keeps EWMA noise from jittering the window. Its snapshot rides in `EngineCore.stats()` → `/metrics`.
- **GPU self-healing circuit breaker** (`app/core.py`). `_CircuitBreaker` tracks consecutive model-forward failures (never client 400s or normal `EngineBusyError` shedding). At the threshold (default 5) it opens for a cooldown (default 10 s); the model thread runs a guarded `torch.cuda.empty_cache()` recovery. Submissions then fail fast with `EngineBusyError` → `503` + `Retry-After`. After the cooldown one half-open probe runs: success closes and resets, failure re-opens. `circuit_open` and `consecutive_failures` ride in `stats()`.

## Hardening (`docs/research/production-hardening-spec.md`)

Contracts the spec adds on top of the rules above. P0, P1, and P2 have shipped;
the parity-gated promotions are the only planned items left.

Shipped in P0:

- **One D2H sync per live batch.** `split_window_batch` runs one batched `argmax`
  and one `.detach().cpu().numpy()` over the whole `(N, T, V)` logits, then slices
  per piece on the CPU. Never one argmax + one copy per piece again.
- **Finals never stall a live batch.** `LiveSession.commit` returns pending finals
  instead of decoding them inline. `EngineCore._run_finals` batches all pending
  finals into one full-context forward per decode signature and settles the
  sessions; the partial result is delivered as soon as the live batch commits.
- **Bounded deferred LM pool.** `_cpu_pool` work is capped by
  `DEFERRED_POOL_MAX_INFLIGHT` (default 4 batches). The model thread waits on the
  semaphore before launching the next LM batch; each piece's log-probs slice is
  freed when its beam finishes. No unbounded queue holding `(B, T, V)` arrays.
- **Buckets need a graph.** `length_buckets` stays `None` unless `TORCH_COMPILE=1`;
  fixed buckets without `torch.compile`/CUDA Graphs are pure padding waste.
- **VAD pool rules.** Offline `regions()` takes a pooled session per call (no global
  lock). Pool size comes from `VAD_POOL_SIZE` (default `max(4, MAX_WS_SESSIONS)`);
  when exhausted, a new live stream degrades to the energy backend instead of
  sharing carried state.
- **Stage timers and new stats keys.** Every live batch times its five stages
  (prepare/forward/split/commit/final). `stats()` adds `queue_wait_p95_ms`,
  `stage_p50_ms`/`stage_p95_ms`, `finals_pending`, and `deferred_inflight`.

Shipped in P1 (`app/accel.py`, all opt-in and torch-guarded):

- **Compiled forward.** `TORCH_COMPILE=1` wraps the model with
  `torch.compile(dynamic=False, mode="reduce-overhead")` once at load, so each
  length bucket gets one CUDA Graph. `warmup` then captures one forward per
  bucket plus the live-window shape, so the first real request pays no compile.
- **Pinned live H2D.** The live path stages its window through an engine-owned
  pinned buffer with `non_blocking=True` (`PinnedStager`), removing the pageable
  `wav.to(device)` stall. Bulk pieces stay pageable.
- **Hybrid encoder cache.** `STREAM_CACHE=hybrid` gives each live session a
  `HybridEncoderCache` (conformer conv state + K/V + post-mix hidden store,
  1.78 MiB/session FP32). The cache-aware forward is parity-gated against the
  windowed path (`scripts/parity_stream.py`) before it becomes the default.
- **Selectable VAD backend.** `VAD_BACKEND=silero|ten|energy`. TEN VAD consumes
  16 ms frames and degrades to energy when the package is missing.
- **Per-session live diarization.** `SessionDiarizer` owns one centroid state per
  live stream and applies the same cosine rule as `OnnxDiarizer.assign`, so a
  stream's finals get consistent labels instead of all `SPEAKER_00`.
- **LM backend knob.** `LM_BACKEND=kenlm|pyctcdecode|k2`; the default stays
  `kenlm` until a replacement passes the parity bar (unit sequence exact on
  >= 99% of utterances, else WER delta <= 0.5%).

Shipped in P2:

- **Word-level timestamps.** `word_timestamps` walks the per-frame CTC argmax,
  collapses runs, and maps units to words at the `▁` boundary at the 40 ms frame
  floor. The bulk path carries each piece's argmax ids through the job (a sink
  list `_run_batch` fills) so `finish_transcribe` builds `Segment.words` with no
  second forward. Words are metadata; they never edit `Segment.text`.
- **LocalAgreement partial stabilization.** `LiveSession.commit` keeps a stable
  word prefix agreed across two successive decodes; the emitted partial only
  ever extends it, so a committed word never disappears when the newest chunk
  flickers. The raw partial still drives the endpoint rule, and the final is
  always the full-context decode, so native output is untouched.
- **Full observability.** `stats()` adds `ttft_p50_ms`/`ttft_p95_ms` (first
  partial after utterance onset), `rtfx` (audio seconds per model second), and
  `batch_size_p50`/`batch_size_p95`; the engine adds a `compile_fallbacks`
  counter. `scripts/benchmark.py` and `scripts/soak.py` drive concurrent live
  streams plus mixed bulk and check the §4.6 bars.

Planned (parity-gated promotions):

- **Cache becomes default** once `scripts/parity_stream.py` passes on GPU
  (newest-chunk text exact on >= 99.9% of steps, finals byte-identical, WER
  delta <= 0.1%).
- **A non-kenlm LM backend becomes default** once it clears the same bar.

## vLLM mapping (and what this is not)

| vLLM concept | This Python engine |
|---|---|
| `EngineCore`: one worker owns the model | `app/core.py::EngineCore` thread/process |
| Frontend submits and awaits | FastAPI async handlers submit and await futures |
| Priority & preemption | realtime > stream_replay > bulk; preemption at sub-batch granularity |
| Admission control & bounded queue | `MAX_QUEUE`, `MAX_INTERACTIVE`, `MAX_INFLIGHT_REQUESTS`, shed with `503` |
| Continuous batching, KV cache, PagedAttention | **None.** CTC runs one forward pass per piece with no autoregressive token steps |

Study vLLM, SGLang, Speaches, WhisperLiveKit, sherpa-onnx, and Riva for ideas — record durable research in `docs/research/`. Do not invent token-level scheduling or KV-cache complexity without a measured win.
