# Server rules (Python)

The Python ASR server: Vietnamese ASR, OpenAI-compatible API, one model-owning `EngineCore`, deployed on GPUStack via Linux Docker images.

## Engine (`app/core.py`, `app/engine.py`)

One worker owns the PyTorch model; handlers submit work and await. Priority, length bucketing, preemption, backpressure, and streaming freeze rules: see `docs/rules/engine.md`.

## Audio pipeline (`app/audio.py`, `app/vad.py`)

- Decode: `soundfile` / WAV in-process; fallback to `ffmpeg` to f32le mono 16 kHz, bounded by `FFMPEG_TIMEOUT_S` (default 60) so a hung decode is killed and fails as `AudioDecodeError` → `400`. Never run on the `asyncio` event loop.
- Resample: `soxr` (or linear fallback) to 16 kHz mono float32.
- Cut: `split_quiet` cuts at the quietest 50 ms window inside the search window before the chunk limit. Pieces ≤ 0.1 s drop.
- Lockstep: `app/audio.py` must mirror `quan_transcribe/audio.py::split_quiet` cut-for-cut so reported segment timestamps line up with decoded pieces.
- Merge: `merge_segments_by_sentence` joins adjacent pieces without terminal punctuation (`.?!…:;`) and gap `< 0.5 s`. Never merge across different speakers, and preserve `speaker`.
- VAD: `VAD` (`regions`) and `StreamVAD` (`process_frame` / `reset`) interfaces. Silero v6 (dual-threshold hysteresis, carried state) with energy detector fallback. Bypass VAD for clips shorter than `VAD_SHORT_BYPASS_S` (default 4 s). Zero-pad edge pieces and short pieces (< 1 s) while keeping original timestamps.
- VAD thresholds are SNR-adaptive, not fixed: an online noise floor and SNR estimate scale the hysteresis pair `(th_on, th_off)` with the measured noise, a short run is kept when its peak probability clears `peak_gate` (instead of a hard `min_speech_ms` floor), and each region's head rolls back to the last noise-floor frame within `preroll_ms`. `StreamVAD.silence_s` grows monotonically and is never reset on a short pause; the Endpointer owns the utterance boundary. See `docs/rules/engine.md` §Leading-word dropout prevention.
- Decode boundary: `pad_for_decode` gives every independent piece (head or after a VAD cut) an adaptive lead-in of one encoder chunk, derived from the checkpoint's `config.json` (`chunk_frames / frame_rate`), filled with the piece's measured noise. Word timestamps subtract the added lead so they stay on the source timeline.

## API (`app/server.py`, `app/formats.py`)

- `POST /v1/audio/transcriptions`: multipart. Params: `file`, `model`, `language` (`vi` default; `vi-VN`, `vi_VN`, `auto` → `vi`; `en`/`english` allowed for code-switching), `prompt` (the OpenAI context field, turned into per-piece CTC bias words by `FastKenLMDecoder`: a bias word is in-vocabulary, takes no `unk_offset`, and earns `+bias_weight` on completion; it never enters the decode signature, so pieces with different prompts still coalesce into one GPU forward), `response_format` (`text|json|verbose_json|srt|vtt`, default `json`), `temperature` (0..1), `stream`, `timestamp_granularities[]` (`segment` or `word`; `word` maps the CTC frame argmax to words at the `▁` boundary, 40 ms floor, and fills verbose_json `words`; verbose_json also carries each segment's real `avg_logprob` and `no_speech_prob` computed from the piece's frame logits), and `chunking_strategy`. `chunking_strategy` is `"auto"` or omitted (Stage 1 adaptive pipeline) or a JSON object `{"type": "server_vad", "threshold", "prefix_padding_ms", "silence_duration_ms"}` applied to this request only (threshold [0,1], prefix_padding_ms [0,5000], silence_duration_ms [50,10000]; invalid → `400` with `param="chunking_strategy.*"`, `code="invalid_value"`). Unknown fields are silently ignored. The legacy custom fields (`left_chunks`, `use_lm`, `beam_width`, `chunk_seconds`, `stream_partials`, `diarize`, `speaker_labels`, `enable_streaming`) are no longer parsed; they are deployment settings or live on `/v1/realtime`.
- Admission: `MAX_INFLIGHT_REQUESTS` caps decoded uploads waiting in RAM; default `0` means no cap, so a burst waits in the queue like vLLM. Over cap returns `503` + `Retry-After: 1` (`server_busy`).
- `GET /v1/audio/transcriptions/stream`: deprecated raw-binary WebSocket shim. Query params: only `format` (`f32` default or `pcm16`) and `api_key`; every other knob is negotiated on `/v1/realtime`. The route logs a deprecation notice pointing at `/v1/realtime`. Handles fragmented frames and odd-byte sample carry. Controls: `stop`, `flush`, `eof`, `ping`. Events: `session.created`, `transcript.text.delta`, `transcript.text.segment`, `transcript.text.done`, `session.closing`, `session.closed`. Admission cap `MAX_WS_SESSIONS` (default 32): over cap, refuse before `session.created` with close 1013 and `server_busy`. Shutdown sends `session.closing` on every live socket and waits `SHUTDOWN_DRAIN_SECONDS` (default 5) before closing the rest. Shed steps keep buffered audio and emit `server_busy`. Cap duration at `MAX_STREAM_SECONDS`.
- `WS /v1/realtime`: OpenAI Realtime transcription with two-way config negotiation. On connect the server sends `session.created` with the full effective config (`id`, `object`, `model`, `modalities`, `input_audio_format`, `input_audio_sample_rate`, `input_audio_transcription`, `turn_detection`). The client may send `session.update` (or `transcription_session.update`) at any time, in the flat shape (`session.input_audio_format`, `session.input_audio_transcription`, `session.turn_detection`) or the nested shape (`session.audio.input.format|transcription|turn_detection`), to negotiate `input_audio_format` (`pcm16`, `g711_ulaw`, `g711_alaw`, plus `sample_rate`), `input_audio_transcription` (`model`, `language`) and `turn_detection` (a `server_vad` object applied to this session immediately, `null` for manual commit, or absent for the Stage 1 adaptive pipeline). The server answers `session.updated` with the resolved config; an invalid update emits an `error` event and keeps the socket and previous config. Audio flows through `input_audio_buffer.append` (base64 in the session encoding, or raw binary frames), decoded and resampled off the event loop. `input_audio_buffer.commit` ends the utterance and keeps the session open for the next turn; `input_audio_buffer.clear` drops buffered audio and resets the decode window. Every utterance carries one `item_id` across `input_audio_buffer.speech_started`/`speech_stopped`/`committed`, `conversation.item.input_audio_transcription.delta` and `.completed`. Deltas are incremental: each carries only the text added since the last delta of the same utterance, so a client that concatenates deltas never duplicates the prefix; a revised partial sends the whole text again. `item_id` resets to `null` after every `final` and after `commit`/`clear`, so the next utterance always gets a fresh item. Same admission cap and drain as the stream socket. The transcript is the model's native output, unchanged.
- SSE (`stream=true`): replays the file through the live decoder. Events: `transcript.text.session`, `transcript.text.delta`, `transcript.text.segment`, `transcript.text.done` (with `duration`, `model`, `language`, `elapsed`), `data: [DONE]`. Set `X-Accel-Buffering: no`.
- Other routes: `GET /v1/models`, `GET /v1/models/{id}`, `GET /health` (`?ready=true` → `503` when not ready), `GET /ready`/`/readyz`, `GET /live`/`/livez`, `GET /metrics` (JSON default; OpenMetrics when `Accept` requests it; strip sensitive deployment keys). The core block carries `queue_wait_p95_ms`, `ttft_p50_ms`/`ttft_p95_ms`, `stage_p50_ms`/`stage_p95_ms` (prepare/forward/split/commit/final), `batch_size_p50`/`batch_size_p95`, `rtfx`, `finals_pending`, and `deferred_inflight`; the top level carries `compile_fallbacks`. `GET /samples`, `GET /samples/{filename}`.
- Auth: `Authorization: Bearer <key>` or `X-Api-Key` when `API_KEY` is set. CORS via `CORS_ORIGINS`.
- Error envelope (OpenAI-compatible): `{"error": {"message", "type", "code", "param"}}`. Always set `Retry-After` header before sending `503`.

## GPUStack & multi-model loading (`app/config.py`)

- GPUStack downloads any Hugging Face repo, mounts it at `{{model_path}}` (may be read-only), and runs `--model-path {{model_path}} --served-model-name {{model_name}} --host {{worker_ip}} --port {{port}}`, polling `health_check_path: /health`.
- Detect checkpoint layout from files present (`config.json` + `units.json` + `model.safetensors`, or `*.pt`), never from hardcoded repo names.
- Load architecture identity (`model_type`, `architectures`, `encoder_id`, `frame_rate`, `chunk_frames`, `max_left_chunks`, `blank_id`/`pad_token_id`) from `config.json`.
- Never write cache files inside `{{model_path}}`; use `HF_HOME`. Support `HF_TOKEN` for gated repos (`qnguyen3/QUAN-Transcribe-1.0`, `google/embeddinggemma-2`).
- Model recognition on `/v1/models/{id}` and `POST /v1/audio/transcriptions` accepts served name, repo id, directory basename, `whisper-1`, and identity names from `config.json` (guard filesystem checks against `..`).
- **Dynamic config (`auto_tune`)**: keep `.env` minimal (`MODEL`, `HOST`, `PORT`, `DEVICE`, `API_KEY`, `HF_TOKEN`, `LOG_LEVEL`). Auto-derive batching, queues, inflight cap, VAD backend/threshold, LM availability, and streaming geometry from hardware probes and `config.json`, logging the effective config once at startup. Explicit env vars still override. Spec: `docs/research/python-rebuild-spec.md`.

## Inference boundary & diarization

- Model calls sit behind a `Transcriber` protocol so unit tests use a fake double (zero GPU, zero network).
- Production backend loads `quan_transcribe.QuanTranscribe` natively (PyTorch + Hugging Face `transformers`, optional KenLM). Keep `gemma4_audio` attention masks (`-1e9`), softmax, and logit soft-cap in FP32.
- Diarization (`app/diarize.py`) is optional metadata (`speaker` field only; never edits text). Only `srt`/`vtt` prefix `[SPEAKER_xx] ` when enabled.

## Shipped contracts (`docs/research/production-hardening-spec.md`)

The spec lands phase by phase; P0, P1, and P2 have all shipped and their
contracts now live in the rules above.

- **Env knobs.** `TORCH_COMPILE`, `VAD_POOL_SIZE`, `DEFERRED_POOL_WORKERS`,
  `DEFERRED_POOL_MAX_INFLIGHT`, `MAX_WS_SESSIONS`, `FFMPEG_TIMEOUT_S`,
  `SHUTDOWN_DRAIN_SECONDS` (P0); `STREAM_CACHE` (`windowed|hybrid|full`),
  `VAD_BACKEND` (`silero|ten|energy`), `LM_BACKEND` (`kenlm|pyctcdecode|k2`)
  (P1). Same `auto_tune` contract: explicit env wins, unset is derived.
- **P2 surface (shipped).** `/v1/realtime` compatibility events, word-level
  timestamps at the 40 ms frame floor, and TTFT/RTFx/batch distribution in
  `/metrics` — all documented in the API section above.
- **Stage 2 surface (shipped).** Pure OpenAI wire on
  `POST /v1/audio/transcriptions` (custom fields removed, `chunking_strategy`
  added), full two-way negotiation on `WS /v1/realtime`
  (`session.created` ↔ `session.update` ↔ `session.updated`, flat and nested
  shapes, G.711 and PCM16, per-session isolation), real
  `input_audio_buffer.clear`, multi-turn `commit`, and `turn_detection: null`
  manual commit. The deprecated `/v1/audio/transcriptions/stream` shim keeps
  only `format` and `api_key`.

## Never

- Touch PyTorch weights outside `EngineCore`.
- Block the `asyncio` event loop with audio/model work.
- Add an output filter (see `docs/rules/native-output.md`).
- Break the error envelope or SSE event names.
