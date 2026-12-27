---
name: engine-review
description: Read-only audit of a diff to the Python ASR serving layer (app/core.py, app/engine.py, app/server.py, app/audio.py, app/vad.py) for concurrency, scheduling, backpressure, GPU sync stalls, and audio-pipeline correctness. Use when reviewing serving PRs or diagnosing slow/503 behavior.
---

# Engine review (Python)

Read-only review of changes to the serving layer. Report concrete findings with `file:line` references; do not edit unless asked.

## 1. One-owner model invariant

`EngineCore` (`app/core.py`) owns the PyTorch model.

- Does any route handler, background task, or helper call the model outside `EngineCore`?
- Is a lock held across an `await` or across a full forward pass (head-of-line blocking)?
- Does a new decode knob change *how* a piece decodes without entering the decode signature `(use_lm, beam_width, language)`?

## 2. Event-loop & GPU efficiency

- Does any request handler run audio decode (`ffmpeg`/`soundfile`), resampling, VAD, diarization, or NumPy heavy loops directly on the `asyncio` event loop instead of a worker thread?
- Are there hidden CUDA sync stalls inside loops (`.item()`, `.cpu()`, `.numpy()`, tensor truthiness)?
- Does `gemma4_audio` keep attention mask (`-1e9`), softmax, and logit soft-cap in FP32?
- Are CUDA tensors leaked into request objects, logs, or tracebacks?

## 3. Backpressure & cancellation

- Are bulk queue, interactive queue, and inflight upload counts all bounded?
- Does saturation return `503` with `Retry-After` (and never swallow `EngineBusyError` or retry unbounded)?
- Does client disconnect (`asyncio.CancelledError`) release queued work and inflight slots immediately?
- Does an oversized job still enter an empty queue without deadlocking forever?

## 4. Priority & preemption

- Interactive steps (live decode, flush) never wait behind bulk uploads.
- Interactive preempts bulk at sub-batch granularity (`subbatch_seconds`).
- At least one sub-batch runs per iteration so bulk work cannot starve into livelock.

## 5. Audio pipeline & native output

- Cut points in `app/audio.py` match `quan_transcribe/audio.py::split_quiet` cut-for-cut.
- Segment merging never drops `speaker`, never merges different speakers, and never edits transcript characters.
- Grep response paths (`app/formats.py`, `app/server.py`) for filter vocabulary (`punctuat|capitaliz|ITN|phoneme`).

## 6. Latency / 503 diagnosis

1. Identify path: bulk (file upload) vs interactive (SSE replay / WebSocket live).
2. A `503` + `Retry-After` means bounded backpressure fired — check queue depth, `MAX_INFLIGHT_REQUESTS`, and drain rate.
3. Check coalescing: are pieces sharing the same decode signature? Check gather window (`WINDOW_MS` / `MAX_REQUESTS`) and padded budget (`max_len * batch`).
4. Check `/metrics` (`rtf`, `p50`/`p95` queue wait, batch sizes, shed count, `active_streams`).
