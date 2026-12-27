# QUAN-Transcribe Python Rebuild & Algorithm Specification

Author: `asr-architect` | Handoff target: `python-coder` | Runtime: Python >= 3.11 + PyTorch + FastAPI (GPUStack Linux Docker).

## 1. Goal & Non-Goals

**Goal:** Rebuild a minimal, fast, native PyTorch ASR server (`app/`, 8 lean modules) that loads any checkpoint in the `QuanCTC` / `EmbeddingGemma-2` family (`qnguyen3/QUAN-Transcribe-1.0`, `5CD-AI/VieGem-ASR`, fine-tunes in `.safetensors` or `.pt`) with zero ONNX export, **minimal `.env`**, **dynamic auto-tuning**, and full agent support over **Offline HTTP**, **SSE**, and **WebSocket**.

**Non-Goals (explicitly deferred):**
- No `grpc_server`, `proto`, or `ui` modules (keep `app/` lean: `cli.py`, `config.py`, `core.py`, `engine.py`, `audio.py`, `vad.py`, `formats.py`, `server.py`).
- No punctuation, capitalization, ITN, or phoneme post-processing (native output contract).
- No stateful Conformer conv/KV cache in v1 (adopt windowed recompute first; revisit only if measured latency exceeds the 480 ms step budget).
- No modification to `quan_transcribe/` (remains immutable parity oracle).

## 2. Invariants Preserved

1. **Native output:** exact raw model transcript reaches Offline, SSE, and WebSocket clients.
2. **One model owner:** only `EngineCore` touches PyTorch weights and CUDA state.
3. **Non-blocking event loop:** decode, resample, VAD, optional diarization, and model calls run off the `asyncio` loop.
4. **Bounded backpressure:** bounded `MAX_QUEUE`, `MAX_INTERACTIVE`, and `MAX_INFLIGHT_REQUESTS`; shed with `503` + `Retry-After` (header set before status).
5. **Protocol boundary:** `Transcriber` protocol allows `pytest` with a fake double (zero GPU, zero network).
6. **Cut-point lockstep:** `app/audio.py::split_quiet` mirrors `quan_transcribe/audio.py::split_quiet` cut-for-cut.

## 3. Algorithms Used

### 3.1 Audio Ingestion, VAD & Cut-Point Algorithm
- **Decode & resample (worker thread):** `soundfile` for WAV/FLAC/OGG/MP3; fallback to `ffmpeg` subprocess (`f32le`, mono, 16 kHz); resample with `soxr` to 16 kHz mono `float32`.
- **Short-clip bypass:** clips `< 4.0 s` skip VAD completely so short 1–3 word commands are never clipped.
- **VAD (dual-mode behind one interface):**
  - Primary: **Silero VAD v6** (32 ms / 512-sample windows, dual-threshold hysteresis `thr=0.5`, `neg=0.35`, carried recurrent state).
  - Fallback: **Energy RMS detector** (`thr=0.01`, 32 ms windows) when `silero-vad` is unavailable.
  - Rules: drop speech runs `< 120 ms`, merge gaps `< 300 ms`, pad edges by `250 ms`.
- **Cut-point lockstep (`split_quiet`):** split each region to `<= 30 s` by finding the minimum-energy 50 ms window inside the trailing 5 s search span. Drop pieces `<= 0.1 s`.
- **Edge zero-padding:** prepend/append synthetic silence (`250 ms`) to pieces starting at offset `0` or shorter than `1.0 s`; keep original sample offsets for reported timestamps.

### 3.2 vLLM-Shaped `EngineCore` Scheduler
- **Single model-owning worker thread:** drains requests from bounded queues; handlers submit work and await `asyncio.Future`.
- **Strict priority & preemption:** `interactive` (live step, flush, short pre-session flush) preempts `bulk` (file pieces) between sub-batches. At least one sub-batch runs per iteration so bulk work never starves into livelock.
- **Decode signature coalescing:** bulk pieces coalesce into one padded forward pass only when `(use_lm, beam_width, language)` match.
- **Padded-cost packing:** sort pieces ascending by length; admit while `max_len * (len(batch) + 1) <= min(batch_seconds, subbatch_seconds) * 16000`.
- **Backpressure & cancellation:** over cap raises `EngineBusyError(retry_after=clamp(1..30, ceil(queued_audio_s / drain_rate)))` → `503` + `Retry-After`. Oversized single job still enters an empty queue. Cancelled futures drop queued pieces immediately and discard in-flight results at settle.

### 3.3 Causal Windowed Streaming & Freeze Rule
- **Encoder geometry:** `gemma4_audio` is causal (`attention_context_right = 0`), chunk = `chunk_frames / frame_rate` (480 ms / 7,680 samples for VieGem-ASR).
- **Window:** recompute `left + 2` chunks (new chunk + left context + 1 chunk reader conv halo). Freeze chunks that leave the window into `head`.
- **VAD-latched endpointing:** latch `has_speech = True` on the first speech frame; accumulate `silence` only after speech starts. Trim buffer (and clear `head`/window state!) only while `!has_speech`. Emit final when `partial == last_partial` and `silence >= endpoint_s` (0.8 s). Hard-cut at `max_utterance_s` (30 s) using `split_quiet`.
- **Full-context re-decode:** on endpoint, hard-cut, or flush, re-decode `head + unfrozen tail` with full context. `LiveStream.flush()` feeds any sub-step pending tail into the session before flushing and preserves any final emitted during that step.

### 3.4 Decoding & Optional Speaker Diarization
- **Greedy CTC (default):** single GPU argmax + repeat collapse + blank drop with **one D2H transfer** per batch.
- **KenLM beam search (auto-enabled only if `lm/` + `kenlm` exist):** prefix beam search with shallow fusion (`alpha`/`beta` from `lm_config.json`, else checkpoint family defaults).
- **Optional diarization:** metadata-only `speaker` field (`SPEAKER_00`, ...). Never edits text; `merge_segments_by_sentence` never merges across different speakers and handles UTF-8 `…`.

## 4. Agent Transport Surface (Offline, SSE, WebSocket)

| Mode | Endpoint | Behavior |
|---|---|---|
| **Offline (buffered)** | `POST /v1/audio/transcriptions` | Multipart upload; supports `text`, `json`, `verbose_json`, `srt`, `vtt`; `language` (`vi`, `en`, `auto→vi`). |
| **SSE streaming** | `POST /v1/audio/transcriptions` (`stream=true`) | Replays audio through live decoder; emits `transcript.text.session`, `transcript.text.delta`, `transcript.text.segment`, `transcript.text.done` (`duration`, `model`, `language`, `elapsed`), `data: [DONE]`; header `X-Accel-Buffering: no`. |
| **WebSocket live** | `GET /v1/audio/transcriptions/stream` | Accepts binary `f32` (default) or `pcm16` with byte-carry across fragments; controls `stop`/`flush`/`eof`/`ping`; emits `session.created`, `transcript.text.delta`, `transcript.text.segment`, `transcript.text.done`, `session.closed`. Shed step retains audio and emits `server_busy`. |
| **Ops** | `/v1/models`, `/health`, `/ready`, `/live`, `/metrics` | OpenAI model card, GPUStack readiness probe, JSON + OpenMetrics stats (sensitive paths stripped). |

## 5. Dynamic Config (`auto_tune`)

Operators only need core env vars in `.env` (`MODEL`, `HOST`, `PORT`, `DEVICE`, `API_KEY`, `HF_TOKEN`, `LOG_LEVEL`). Everything else auto-tunes once at startup from hardware probes and checkpoint `config.json` (any explicit env var still overrides):

| Setting | Dynamic formula / source |
|---|---|
| `device` / `dtype` | `cuda` (`bfloat16` autocast, FP32 mask/softmax/soft-cap) if GPU available; else `mps`; else `cpu` (`float32`). |
| `stream_step_s` / `left_chunks` | From checkpoint `config.json` (`chunk_frames / frame_rate`, `max_left_chunks`); fallback `0.48 s` / `8`. |
| `batch_seconds` | CUDA: `min(600, max(60, int(free_vram_gb * 25)))`; CPU/MPS: `60`. |
| `subbatch_seconds` | CUDA: `60` if `free_vram_gb >= 12` else `30`; CPU: `30`. |
| `window_ms` / `max_requests` | CUDA: `20 ms` / `8`; CPU: `10 ms` / `4`. |
| `max_queue` | `max(32, min(512, int(avail_ram_gb * 16)))`. |
| `max_inflight_requests` | `0` (no admission cap; the queue is the only backpressure). |
| `vad_backend` / `vad_threshold` | `silero` (`0.5` / `0.35`) if `silero-vad` installed; else `energy` (`0.01`). |
| `use_lm` | `True` only when both `kenlm` is importable and `lm/*.bin` exists; else `False`. |
| `served_model_name` | CLI `--served-model-name`, else repo name / directory basename from `MODEL`. |

Log the resolved effective config once at startup as a single structured JSON log line.

## 6. Memory, Latency, Failure Modes & Parity Plan

- **Memory budget:** peak host RAM ≈ `max_inflight_requests * decoded_30s_to_300s_f32`; peak GPU VRAM ≈ weights (~1–1.5 GB) + `max_batch_samples` activations (~2–4 GB at `batch_seconds=600`). Keep `gemma4_audio` mask (`-1e9`), softmax, and logit soft-cap in FP32.
- **Target latency:** GPU RTF < `0.02`, live step well under `480 ms`; CPU RTF < `0.5` for short calls.
- **Failure modes:**
  - Read-only `{{model_path}}` on GPUStack: never write inside it; cache to `HF_HOME`.
  - Gated HF repo (`qnguyen3/QUAN-Transcribe-1.0`, `google/embeddinggemma-2`): require `HF_TOKEN` with clear error message.
  - Client disconnect: cancel future, release queued pieces and inflight slot.
  - Queue full: return `503` + `Retry-After` (set before status).
  - Corrupt audio: return `400 invalid_audio_file`.
- **Verification & parity tests (`pytest`, zero GPU):**
  - Fake `Transcriber` asserts byte-exact native output across Offline (`text`, `json`, `verbose_json`, `srt`, `vtt`), SSE, and WebSocket.
  - Tests prove `split_quiet` cut-point parity with `quan_transcribe/audio.py`, interactive preemption, `503` + `Retry-After`, disconnect cancellation, VAD short-clip bypass + edge padding, `!has_speech` trim reset, `flush` pending tail preservation, and `auto_tune` formulas.
  - Optional GPU parity test checks logits/WER parity against `quan_transcribe` on `samples/`.
