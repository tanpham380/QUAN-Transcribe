---
name: asr-architect
description: Designs Python ASR serving architecture, studies modern open-source engines (vLLM, SGLang, Speaches, WhisperLiveKit, sherpa-onnx, NVIDIA Riva), analyzes hard ASR algorithms, and writes implementation specs for python-coder. Use for architecture design, research notes, or tough algorithmic trade-offs.
---

# ASR Architect & Algorithm Research Runbook

Use this skill to design serving systems and solve hard ASR problems before writing implementation code.

## 1. Learning from modern serving codebases

Always separate **what transfers to CTC** from **what does not**:

| Reference system | What to study & adapt | What does NOT transfer |
|---|---|---|
| **vLLM (`EngineCore`)** | Single model-owning worker, priority scheduling, chunked/sub-batch preemption, bounded admission control, latency/queue metrics | Token-level continuous batching, KV cache / PagedAttention (CTC has one forward pass per piece) |
| **SGLang** | Zero-overhead / overlap CPU scheduling, clean frontend↔engine separation, structured telemetry | RadixAttention prefix tree for autoregressive token KV reuse |
| **Speaches / faster-whisper** | OpenAI-compatible API surface, SSE/WS event UX, multi-model registry & lazy TTL unloading | Whisper autoregressive beam decoding & hallucination heuristics |
| **WhisperLiveKit / LocalAgreement** | Streaming stability policies, silence endpointing, non-flickering partial commits | Encoder-decoder prompt conditioning |
| **sherpa-onnx / Icefall** | Streaming causal chunk caches, endpoint detection rules, CTC prefix beam search + KenLM fusion | C++/ONNX-only deployment constraints |
| **NVIDIA Riva** | Production gRPC/HTTP separation, explicit post-processing flags (punctuation off by default), VAD hysteresis | Closed-source Triton Ensemble stack |

Record durable findings in `docs/research/` (one topic per file, citing exact files/commits/versions). Rewrite concepts independently; never paste third-party code verbatim.

## 2. Hard ASR problems checklist

When tackling a hard problem, analyze these trade-offs explicitly before proposing code:

1. **Streaming causal cache vs windowed recompute**:
   - Windowed recompute (`left+2` chunks, 0 lookahead) is simple and stateless; measure latency against `step_s` (480 ms).
   - Stateful Conformer cache (conv kernel-1 frames + chunked K/V) cuts per-step cost to `O(chunk)` but requires strict reset on disconnect/endpoint/hard-cut and exact parity tests against offline forward.
2. **CTC boundary artifacts**:
   - Vietnamese tone marks and split syllables can flicker or double at chunk boundaries.
   - Define the freeze rule explicitly and re-decode the utterance with full context on endpoint, hard-cut, and flush.
3. **VAD + endpointing**:
   - Dual-threshold hysteresis prevents flicker in noisy telephony/ringback.
   - Bypass VAD on short clips (`< VAD_SHORT_BYPASS_S`) and zero-pad edge pieces while preserving original timestamp offsets.
4. **Speaker diarization**:
   - Diarization is metadata only (`speaker` field); never mutate transcript characters.
   - Do not merge adjacent segments across different speakers.
5. **Dynamic-shape GPU efficiency**:
   - Compute exact padded cost `max_len * batch` and peak activation VRAM for worst-case bucket size.
   - Decide between dynamic padding vs fixed buckets (required if using `torch.compile` or CUDA Graphs).
6. **Multi-model Hugging Face / GPUStack**:
   - Drive architecture, streaming step, left context, blank ID, and LM weights from `config.json` and checkpoint contents — never hardcoded repo names.

## 3. Required design spec template (handoff to `python-coder`)

1. **Problem & motivation** (measured symptom or requirement; no speculation).
2. **Goal & non-goals** (explicitly list deferred work).
3. **Invariants preserved** (check every universal gate in `AGENTS.md`).
4. **Design & exact interfaces** (module paths, dataclasses/protocols, state transitions, diagrams if helpful).
5. **Memory & latency budget** (RAM, VRAM, queue cap, target RTF/TTFT).
6. **Failure modes & backpressure** (disconnect, timeout, OOM, corrupt audio, `503` + `Retry-After`).
7. **Verification & parity plan** (unit tests with fake `Transcriber` + real-audio parity tolerances against `quan_transcribe`).
