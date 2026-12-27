# Python standards

The live ASR server targets **Python >= 3.11**, managed with `uv` (`pyproject.toml`, `uv.lock`), linted with `ruff`, and tested with `pytest`. `quan_transcribe/` is excluded from `ruff` on purpose.

## Target layout

```text
app/                  # Python serving layer (rebuild baseline: git commit 4458318)
├── cli.py            # CLI entrypoint (`quan-asr-server`)
├── config.py         # env-driven Settings + checkpoint config.json identity
├── core.py           # EngineCore: single model-owning worker, priority, bucketing, backpressure
├── engine.py         # ASR engine wiring, live session, streaming replay, metrics
├── audio.py          # decode (soundfile/ffmpeg), resample, split_quiet lockstep, merge
├── vad.py            # VAD / StreamVAD (Silero v6 + energy fallback)
├── diarize.py        # optional speaker diarization (metadata only)
├── formats.py        # text, json, verbose_json, srt, vtt rendering
├── schemas.py        # typed request/response schemas and OpenAI error envelope
└── server.py         # FastAPI HTTP, SSE, WebSocket, auth, health, metrics
quan_transcribe/      # upstream inference library (immutable parity oracle; no ruff)
tests/                # deterministic pytest suite (fake Transcriber, zero GPU/network)
scripts/              # benchmark, parity, smoke, and helper scripts
deploy/               # GPUStack custom backend manifests
```

## Conventions

- **Typing**: use `from __future__ import annotations`, built-in generics (`list[str]`, `dict[str, Any]`, `X | None`), `typing.Protocol` for model boundaries, `enum.StrEnum`, and `@dataclass(slots=True, frozen=True)` for immutable configs/events.
- **Errors**: raise typed domain exceptions (e.g. `EngineBusyError(retry_after=...)`, `UnsupportedAudioError`, `ModelNotFoundError`) and map them once in `app/server.py` to the OpenAI error envelope. Never write bare `except:`.
- **Logging**: use `logging.getLogger(__name__)` with structured fields. Never `print()` in server code.
- **Async & threads**: the `asyncio` event loop handles I/O only. Offload decode, resample, VAD, and diarization to worker threads. Only `EngineCore` touches PyTorch weights and CUDA state. Never hold a lock across `await` or a model call.
- **Monotonic clocks**: measure timeouts, latency, and silence tails with `time.monotonic()` / `time.perf_counter()`.
- **Config**: read from env via `Settings.from_env()` with CLI overrides (`--model-path`, `--model`, `--served-model-name`, `--host`, `--port`). Read checkpoint identity (`frame_rate`, `chunk_frames`, `max_left_chunks`, `blank_id`) from `config.json`, never hardcoded repo lists.
- **Tests**: deterministic, parameterized `pytest` tests using a fake `Transcriber` double — no GPU, no model downloads, no network.
- **Style**: plain-language docstrings and comments explaining *why*, not *what*. No dead or commented-out code.

## Verify

```bash
uv run ruff check app tests scripts
uv run ruff format --check app tests scripts
uv run pytest
```
