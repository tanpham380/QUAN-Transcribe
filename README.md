# QUAN-Transcribe

[![Model](https://img.shields.io/badge/%F0%9F%A4%97-QUAN--Transcribe--1.0-yellow)](https://huggingface.co/qnguyen3/QUAN-Transcribe-1.0)
[![Docker Hub](https://img.shields.io/badge/docker%20hub-phamthanhtanlop92%2Fquan--asr-blue)](https://hub.docker.com/r/phamthanhtanlop92/quan-asr)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB)](https://www.python.org/)
[![Model license: Gemma](https://img.shields.io/badge/model%20license-Gemma%20Terms-black)](https://ai.google.dev/gemma/terms)
[![Server license: Apache-2.0](https://img.shields.io/badge/server%20license-Apache--2.0-blue)](https://www.apache.org/licenses/LICENSE-2.0)

A Vietnamese speech recognition server in Python. It serves
[QUAN-Transcribe-1.0](https://huggingface.co/qnguyen3/QUAN-Transcribe-1.0) and
other checkpoints in the `QuanCTC` / `EmbeddingGemma-2` family behind an
OpenAI-compatible API, streams over SSE and WebSocket, and deploys on GPUStack
with one image for CPU and one for NVIDIA GPU. PyTorch and Hugging Face
`transformers` run natively, so any `.safetensors` or `.pt` checkpoint loads
directly. One forward pass per audio piece: a CTC reader on Google's
EmbeddingGemma-2 audio encoder, no autoregressive decoder, no KV cache. It
recognises Vietnamese and English code-switching.

- Model repo (weights, vocab, language model): <https://huggingface.co/qnguyen3/QUAN-Transcribe-1.0>
- Docker images: <https://hub.docker.com/r/phamthanhtanlop92/quan-asr> (`latest-cpu`, `latest-gpu`)
- This repo: <https://github.com/tanpham380/QUAN-Transcribe>

## Features

- `POST /v1/audio/transcriptions`, buffered and SSE-streaming, with `text`,
  `json`, `verbose_json`, `srt` and `vtt` output formats and segment or word
  timestamps, plus OpenAI `chunking_strategy` (`"auto"` or a `server_vad`
  object applied per request).
- OpenAI Realtime transcription at `WS /v1/realtime`: two-way session
  negotiation (`session.created` / `session.update` / `session.updated`),
  `pcm16` and G.711 audio, server VAD or manual commit, multi-turn buffers.
  The raw-binary `GET /v1/audio/transcriptions/stream` socket stays as a
  deprecated shim.
- `GET /v1/models`, `/health`, `/ready`, `/metrics`.
- VAD on by default: skips silence, cuts pieces on real pauses.
- 4-gram KenLM beam search on by default for lower word error rate.
- One model-owning `EngineCore` thread: priority classes, coalescing of equal
  decode signatures, preemption, and backpressure that sheds with `503` +
  `Retry-After` instead of parking unbounded work.
- Every response carries the model's raw transcript: no punctuation,
  capitalization or inverse text normalisation stage. The contract lives in
  `docs/rules/native-output.md`.

## Quick start

CPU, from Docker Hub:

```bash
docker run --rm -p 8000:8000 \
  -e MODEL_PATH=/models \
  -v "$PWD/models:/models:ro" \
  phamthanhtanlop92/quan-asr:latest-cpu
```

NVIDIA GPU:

```bash
docker run --rm --gpus all -p 8000:8000 \
  -e MODEL_PATH=/models \
  -v "$PWD/models:/models:ro" \
  phamthanhtanlop92/quan-asr:latest-gpu
```

Without a mounted directory the image downloads the default model from
Hugging Face into its cache.

Transcribe a file:

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio.mp3
# {"text":"xin chào tôi tên là nam"}
```

`language` accepts `vi`, `en` and `auto` (the model has no language
conditioning; `auto` means vi).

## GPUStack

1. Import `deploy/gpustack-backend.yaml` on the Inference Backends page. It
   declares two versions: `1.0.1` (CUDA image, scheduled on GPU workers) and
   `1.0.1-cpu` (CPU image, scheduled anywhere).
2. Create a model from the Hugging Face repo
   `qnguyen3/QUAN-Transcribe-1.0`, category Speech-to-Text, backend
   `QUAN-ASR-Server-custom`, version Auto.
3. GPUStack downloads the repo into `{{model_path}}` and passes it as
   `MODEL_PATH`; the server loads the checkpoint from the directory.

VAD and the LM are server defaults, so the form needs no extra environment
variables.

## API

| Route | Purpose |
|-------|---------|
| `POST /v1/audio/transcriptions` | Buffered or SSE transcription (multipart) |
| `WS /v1/realtime` | OpenAI Realtime transcription with session negotiation |
| `GET /v1/audio/transcriptions/stream` | Deprecated raw-binary WebSocket shim |
| `GET /v1/models` | Model list and one model's details |
| `GET /health`, `/ready`, `/live` | Liveness and readiness probes |
| `GET /metrics` | Prometheus metrics |

Buffered, subtitles:

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio.mp3 -F response_format=srt
```

Streaming over SSE: add `stream=true`. The server sends
`transcript.text.session`, `transcript.text.delta` (or `.segment`), and
`transcript.text.done` events.

WebSocket: send 16 kHz mono float32 frames of 480 ms; the server replies with
the same event types over the socket.

## Configuration

Environment variables, with defaults. CLI flags `--model-path`,
`--served-model-name`, `--host`, `--port` win over the environment.

| Variable | Default | Meaning |
|----------|---------|---------|
| `MODEL_PATH` | `qnguyen3/QUAN-Transcribe-1.0` | Checkpoint directory or repo id |
| `SERVED_MODEL_NAME` | `QUAN-Transcribe-1.0` | Name reported by `/v1/models` |
| `DEVICE` | auto | Pin `cpu` or `cuda` |
| `HOST`, `PORT` | `0.0.0.0`, `8000` | Bind address |
| `API_KEY` | unset | Require a bearer token |
| `USE_VAD` | `false` | Skip silence, cut on real pauses |
| `USE_LM` | auto (on with `LM_PATH`) | 4-gram KenLM beam search |
| `LM_PATH` | model's `lm/` | KenLM model location |
| `BEAM_WIDTH` | `32` | Beams kept by the beam search |
| `CHUNK_SECONDS` | `30` | Max piece length for file audio |
| `MAX_QUEUE` | auto | Queued pieces; full sheds with 503 |
| `MAX_WS_SESSIONS` | `32` | Live WebSocket admission cap |
| `TORCH_COMPILE` | `false` | Compile the model; enables length buckets on CUDA |
| `STREAM_CACHE` | `windowed` | Live encoder cache: `windowed`, `hybrid`, `full` |
| `VAD_BACKEND` | `silero` | `silero`, `ten`, or `energy` |
| `LM_BACKEND` | `kenlm` | `kenlm`, `pyctcdecode`, or `k2` |
| `FFMPEG_TIMEOUT_S` | `60` | Cap one ffmpeg decode |
| `LOG_LEVEL` | `info` | Log level |

The full list lives in `app/config.py`.

## Engine

One `EngineCore` worker thread owns the model. Callers submit work and await;
interactive work (a live step or flush) runs immediately, bulk work coalesces
into padded batches when their decode signatures match. Queues are bounded; a
full queue sheds with `503` + `Retry-After`. Design and invariants:
`docs/rules/engine.md`.

## Repository layout

- `app/` - the live server: FastAPI routes, `EngineCore`, engine, audio, VAD,
  formats, config.
- `quan_transcribe/` - the Python inference library, kept as the semantics
  reference and parity oracle.
- `scripts/` - parity, benchmark, soak, and sample tools.
- `deploy/` - GPUStack backend manifest.
- `Dockerfile`, `Dockerfile.cpu` - CUDA and CPU images.
- `docs/rules/` - the rules agents and humans follow.

## Development

```bash
uv run ruff check app tests scripts
uv run ruff format --check app tests scripts
uv run pytest
```

Tests need no GPU, no network and no model download: the fake `Transcriber`
double is the default.

## License

Server: Apache-2.0. Model weights: Gemma Terms.
