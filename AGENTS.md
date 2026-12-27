# AGENTS.md: quan-transcribe (Python)

This file is the always-on entry point for AI agents in this repository. It holds hard constraints, role boundaries, and pointers to detailed rules in `docs/rules/`. One fact, one home: do not repeat rule content here.

## Plain language rules

Apply these rules to every reply, commit message, design doc, and code comment:

- Lead with a one-sentence conclusion. Follow with evidence, then details.
- Keep sentences short (about 25 words or fewer). Use active voice and present tense.
- Define each term or abbreviation the first time you use it, unless common in software (API, URL, JSON).
- Prefer the plain word. Use one term per concept. Keep exact names, paths, commands, and numbers unchanged.
- Use lists and headings instead of long paragraphs.
- Mark guesses as "likely" or "unverified". Report failed checks as failures.

### Project glossary

- **ASR**: automatic speech recognition. This server transcribes Vietnamese (with English code-switching).
- **CTC**: Connectionist Temporal Classification. One forward pass per piece of audio; no autoregressive decoding and no KV cache.
- **EngineCore**: the single worker thread or process that owns the PyTorch model (`app/core.py`).
- **Interactive / bulk**: the two priority classes. Interactive = live step or flush, runs first. Bulk = file pieces, coalesced into padded batches.
- **Decode signature**: `(use_lm, beam_width, language)`. Pieces coalesce into one forward pass only when their signatures match.
- **Length bucketing**: padding variable-length audio pieces to similar lengths (or fixed buckets) so batches waste less compute and recompile less.
- **SSE**: server-sent events over HTTP, used for streaming transcripts.
- **VAD**: voice activity detection, which skips silence and splits speech at real pauses.
- **Native output**: the model's exact raw transcript without punctuation, capitalization, ITN (inverse text normalization), or phoneme stages.
- **`quan_transcribe/`**: the upstream Python inference library kept as the semantics reference and parity oracle.
- **GPUStack**: the serving platform that downloads a Hugging Face repo, mounts it at `{{model_path}}`, and launches our Docker container.
- **vLLM**: the reference serving architecture we adapt in shape (not token-level strategy). See `docs/rules/engine.md`.

## Project overview

Vietnamese ASR server in **Python >= 3.11** (managed with `uv`, `pyproject.toml`, `ruff`, `pytest`), deployed on **GPUStack** via **Linux Docker images** (`Dockerfile`, `Dockerfile.cpu`).

Running PyTorch + Hugging Face `transformers` natively removes the ONNX export barrier: any checkpoint in the `QuanCTC` / `EmbeddingGemma-2` family (`qnguyen3/QUAN-Transcribe-1.0`, `5CD-AI/VieGem-ASR`, and fine-tunes in `.safetensors` or `.pt`) loads directly without conversion.

- **Target live server**: `app/` (Python FastAPI + EngineCore).
- **Reference library**: `quan_transcribe/` (do not modify or lint; parity oracle).

## Agent role split

- **`asr-architect`** (`.agents/agents/asr-architect.md`): principal systems architect and algorithm engineer. Studies modern serving engines (vLLM, SGLang, Speaches, WhisperLiveKit, sherpa-onnx, NVIDIA Riva) and hard ASR problems. Owns design specs, `docs/research/`, `docs/rules/`, parity/latency budgets, and architecture reviews.
- **`python-coder`** (`.agents/agents/python-coder.md`): senior Python implementation engineer. Owns `app/`, `tests/`, `scripts/`, `Dockerfile`, `Dockerfile.cpu`, `deploy/gpustack-backend.yaml`, and `pyproject.toml`. Uses the `python-pro` skill to implement specs cleanly and pass `ruff` + `pytest`.

## How tools load `.agents/`

- **Both Antigravity and OpenCode** always load root `AGENTS.md`.
- **Antigravity** discovers `.agents/rules/*.md`, `.agents/agents/*.md`, and `.agents/skills/*/SKILL.md` with progressive disclosure. Only `.agents/rules/core.md` lives in `.agents/rules/` to stay well under the 24 KB per-file limit and 20,000-token rules budget.
- **OpenCode** loads root `AGENTS.md`, `.agents/rules/*.md`, and discovers `.agents/skills/`.
- **Neither tool** auto-loads `docs/rules/`. Read every required rule in the table below before editing.

## Build / test / verify

```bash
uv run ruff check app tests scripts
uv run ruff format --check app tests scripts
uv run pytest
```

If `uv` is absent, use `.venv-test/bin/ruff` and `.venv-test/bin/pytest`. Default tests need no GPU, no network, and no model download (use a fake `Transcriber` double). `quan_transcribe/` is excluded from `ruff` in `pyproject.toml`.

## Where to find things

| Topic | File |
|-------|------|
| Always-on bootstrap: universal gates | `.agents/rules/core.md` |
| Customization index & SSOT rules | `.agents/README.md` |
| Architect profile | `.agents/agents/asr-architect.md` |
| Python coder profile | `.agents/agents/python-coder.md` |
| Skills: `python-pro`, `asr-architect`, `engine-review`, `native-output`, `validate` | `.agents/skills/` |
| Engine design: EngineCore, priority, bucketing, preemption, backpressure, vLLM mapping | `docs/rules/engine.md` |
| Server surface: API routes, SSE, WebSocket, audio, VAD, diarization, GPUStack | `docs/rules/asr.md` |
| Python standards & target layout | `docs/rules/python-standards.md` |
| Native output contract | `docs/rules/native-output.md` |
| Inference library contract | `docs/rules/inference-library.md` |
| Engine rebuild research | `docs/research/engine-rebuild.md` |
| Python rebuild & dynamic-config spec (handoff to `python-coder`) | `docs/research/python-rebuild-spec.md` |
| ASR serving research | `docs/research/asr-serving.md` |
| Production CPU/GPU notes | `docs/research/production-cpu-gpu.md` |
| `gemma4_audio` tower & reader contract | `docs/research/vllm-embedding-gemma2.md` |
| Production hardening spec (handoff to `python-coder`) | `docs/research/production-hardening-spec.md` |
| GPUStack backend manifests | `deploy/gpustack-backend.yaml`, `deploy/gpustack-backend-source.yaml` |
| Linux Docker images (Python GPU/CPU) | `Dockerfile`, `Dockerfile.cpu` |

## Required rules (read before editing)

| Directory / work type | Required rules / skills |
|-----------------------|-------------------------|
| `app/core.py`, `app/engine.py` | `engine.md` + `python-standards.md` + skill `python-pro` |
| `app/server.py`, `app/formats.py`, `app/schemas.py` | `asr.md` + `native-output.md` + `python-standards.md` + skill `native-output` |
| `app/audio.py`, `app/vad.py`, `app/diarize.py` | `asr.md` + `python-standards.md` + skill `python-pro` |
| `app/config.py`, `deploy/`, `Dockerfile`, `Dockerfile.cpu` | `asr.md` + `python-standards.md` |
| `quan_transcribe/` | `inference-library.md` (do not lint or reformat) |
| Architecture specs, `docs/research/`, hard ASR algorithms | `engine.md` + `asr.md` + skill `asr-architect` |
| Any engine or serving PR review | skill `engine-review` |
| Docs under `.agents/` | `.agents/README.md` |

## Hard constraints (details: `docs/rules/`)

1. **Native output contract.** Every response carries the model's raw transcript: no punctuation, capitalization, ITN, or phoneme stage. Detail: `docs/rules/native-output.md`.
2. **One owner of the model.** Only `EngineCore` touches PyTorch model weights and GPU state. Request handlers submit work and await. Detail: `docs/rules/engine.md`.
3. **Never block the `asyncio` event loop.** Audio decoding, resampling, VAD, diarization, and model calls run off the event loop (worker threads or `EngineCore`).
4. **Backpressure, not slowdown.** Bounded queues and bounded inflight uploads; when full, shed with `503` + `Retry-After`. Never park unbounded work.
5. **Inference behind a protocol.** Define a small `Transcriber` protocol so unit tests run with a fake double (no GPU, no network, no model download).
6. **`quan_transcribe/` stays untouched as parity oracle.** Do not lint, reformat, or silently alter its numerics.
7. **Cut points stay in lockstep.** `app/audio.py` mirrors `quan_transcribe/audio.py::split_quiet` cut-for-cut so reported timestamps match decoded pieces.

## Keep in sync (same commit or PR)

- Route, SSE event name, WebSocket message, or error envelope change: update `docs/rules/asr.md`.
- Scheduler, batching, preemption, or vLLM mapping change: update `docs/rules/engine.md`.
- Checkpoint layout, streaming geometry, or LM contract change: update `docs/rules/inference-library.md`.
- New output processing decision: record in `docs/rules/native-output.md` first.
- New rule, skill, or profile: update `.agents/README.md` and the pointer table above.

## Acceptance requirements

- Run `ruff check`, `ruff format --check`, and `pytest` on `app tests scripts` before finishing; report exact results.
- Prove the native output contract with a test asserting exact model text reaches HTTP, SSE, and WebSocket clients.
- Architecture specs handed to `python-coder` must include invariants, memory/latency budget, failure modes, and parity tests.
