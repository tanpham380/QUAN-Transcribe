---
trigger: model_decision
description: "Always-on session bootstrap for quan-transcribe (Python ASR server): rule loading map and universal gates."
---

# Core session rules

Write plain language. Define each term the first time you use it. Lead with the conclusion, then evidence, then details.

`.agents/rules/` holds ONLY this file to stay lean under Antigravity's rules budget. Detailed rules live in `docs/rules/` and load on demand.

## How to load repo guidance

1. Root `AGENTS.md` is always loaded: hard constraints, role split (`asr-architect` vs `python-coder`), and pointer tables.
2. Before editing code, read every rule listed for your area in `AGENTS.md` "Required rules".
3. Activate skills on demand: `python-pro` for Python code, `asr-architect` for design/research, `engine-review` for serving diffs, `native-output` for response paths, `validate` for checks.
4. `.agents/README.md` is the single index of `.agents/` and `docs/rules/`.

## Universal gates (every task)

- **Native output contract**: raw model transcript reaches the client unfiltered. No output filter without a decision in `docs/rules/native-output.md`.
- **One owner of the model**: only `EngineCore` touches PyTorch weights and GPU state. Handlers submit and await.
- **Non-blocking event loop**: never run decode, resample, VAD, diarization, or tensor ops directly on the `asyncio` event loop.
- **Backpressure**: bounded queues and inflight cap; shed with `503` + `Retry-After`. Never park unbounded work.
- **Protocol boundary**: inference sits behind a `Transcriber` protocol; tests use a fake double (no GPU, no network, no model download).
- **Reference oracle**: `quan_transcribe/` stays excluded from `ruff` and untouched as the parity reference.
- **Verify before done**: `ruff check`, `ruff format --check`, and `pytest` pass on Python code you touch.
- **Single source of truth**: keep `.agents/` lean; one fact, one home.
- **Independent rewrite**: study reference engines (vLLM, SGLang, Speaches, WhisperLiveKit, sherpa-onnx, Riva) for ideas and invariants; never paste verbatim.
