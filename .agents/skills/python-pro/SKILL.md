---
name: python-pro
description: Writes, reviews, profiles, and refactors modern Python 3.11+ code for async FastAPI/WebSocket ASR serving and PyTorch GPU inference in this repository. Use whenever editing app/, tests/, or scripts/.
---

# Python Pro (quan-transcribe edition)

Idiomatic, production-grade Python >= 3.11 for a low-latency async ASR server backed by PyTorch.

## Project precedence

`docs/rules/python-standards.md`, `docs/rules/engine.md`, `docs/rules/asr.md`, and `docs/rules/native-output.md` win on any conflict.

- **Do not modify or lint `quan_transcribe/`** (excluded from `ruff` in `pyproject.toml`).
- **One owner of the model**: only `EngineCore` touches PyTorch weights or CUDA state.
- **No event-loop blocking**: decode, resample, VAD, diarization, and model calls never run on the `asyncio` loop.
- **Native output**: never add punctuation, capitalization, ITN, or phoneme filters.
- For GPU hot-path details (`inference_mode`, `autocast`, sync stalls, bucketing, CUDA Graphs, VRAM profiling), read [references/pytorch-serving.md](./references/pytorch-serving.md).

## Modern Python 3.11+ defaults

- **Strict, lightweight types**: use `from __future__ import annotations`, built-in generics (`list[str]`, `dict[str, Any]`, `X | None`), `typing.Protocol` for interfaces (like `Transcriber`), `enum.StrEnum` for closed string sets, and `@dataclass(slots=True, frozen=True)` for immutable value objects.
- **Control flow**: guard early, keep the happy path unindented, and use `match` for structured message/command dispatch (such as WebSocket controls).
- **Stdlib first (Necessity Ladder)**: before adding a dependency or helper, check whether the problem already lives in the repo, the Python 3.11+ stdlib (`asyncio`, `collections.deque`, `contextlib.asynccontextmanager`, `dataclasses`, `heapq`, `pathlib`, `time.monotonic`), or `pyproject.toml`.
- **Structured logging**: use `logging.getLogger(__name__)` with lazy formatting or `extra={...}` fields; never `print()` in library/server code.
- **Resource hygiene**: manage locks, temp files, subprocesses (`ffmpeg`), and background tasks with `with` / `async with` and explicit `finally` cleanup.

## `asyncio` & concurrency rules

- **Event loop is I/O-only**: offload CPU-bound work (audio decode, resampling, VAD, diarization) via `asyncio.to_thread` or a bounded executor. Never starve the loop with NumPy/FFmpeg calls.
- **Bounded queues everywhere**: use `asyncio.Queue(maxsize=...)` or bounded `deque` + `Condition`. Never buffer unbounded uploads or audio chunks in memory.
- **Propagate cancellation**: handle `asyncio.CancelledError` cleanly — release queued work and inflight slots, drop disconnected streaming sessions, and always re-raise `CancelledError` unless shutting down the root task.
- **Use monotonic time**: measure timeouts, queue waits, RTF (real-time factor), and silence tails with `time.monotonic()` / `time.perf_counter()`, never `time.time()`.
- **Clean shutdown**: cancel background tasks, drain `EngineCore` up to `SHUTDOWN_DRAIN_SECONDS`, fail remaining waiters with a typed busy error, and await task completion before exiting.

## Error handling & trust boundaries

- Validate HTTP multipart uploads, WebSocket frames, sample formats, `beam_width`, and `language` at the API edge.
- Raise typed domain exceptions (for example `EngineBusyError`, `UnsupportedAudioError`, `ModelNotFoundError`) carrying `retry_after` when applicable; map them once at the API layer to the OpenAI error envelope.
- Never write bare `except:` or swallow `Exception` silently. Chain causes with `raise ... from err`.
- Never hold a lock across `await` or across a model forward pass.

## Testing discipline

- Write fast, deterministic `pytest` tests using a fake `Transcriber` double (zero GPU, zero network, zero model downloads).
- Prefer `@pytest.mark.parametrize` for input matrix cases (formats, languages, boundary lengths, error codes).
- Test async routes and SSE/WebSocket flows end-to-end with `httpx.AsyncClient` / `ASGITransport` or Starlette `TestClient`.
- Every scheduler or backpressure change needs a test proving preemption, cancellation release, and `503` + `Retry-After`.
- Every response-path change needs a test proving the exact fake transcript reaches buffered HTTP, SSE, and WebSocket unchanged.

## Verification

Run before finishing any Python edit:

```bash
uv run ruff check app tests scripts
uv run ruff format --check app tests scripts
uv run pytest
```

If `uv` is unavailable, run `.venv-test/bin/ruff` and `.venv-test/bin/pytest`. Report exact failures as failures.
