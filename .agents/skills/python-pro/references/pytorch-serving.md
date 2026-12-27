# PyTorch GPU Serving Hot-Path Reference

Read this guide when editing `app/core.py`, `app/engine.py`, or any PyTorch inference, batching, or profiling code.

## 1. Inference mode & precision traps

- Wrap all forward passes in `torch.inference_mode()` (faster and lower overhead than `torch.no_grad()` because it disables view tracking too).
- On CUDA, wrap matmul-heavy forward passes in `torch.autocast("cuda", dtype=torch.bfloat16)` — **not** FP16.
- **Trap in `gemma4_audio`**: keep attention masks (`-1e9` invalid logits value), softmax, and logit soft-cap (`50.0 * tanh(...)`) in FP32. FP16 overflows `-1e9` to `-inf`/NaN.
- Set `model.eval()` once at load time inside `EngineCore`, and warm up common buckets during startup (`PRELOAD=true`) so the first client request avoids JIT/cuDNN autotune spikes.

## 2. Eliminate GPU synchronization stalls

Every call that forces CUDA to wait for the GPU destroys throughput:

- Never call `.item()`, `.cpu()`, `.numpy()`, `print(tensor)`, or Python `if tensor:` inside the per-frame or per-layer loop.
- Run greedy CTC argmax, repeat collapse, and blank filtering in one batched GPU op (or copy logits/argmax **once** per batch with a single D2H transfer).
- When copying variable audio batches from CPU to GPU, reuse pre-allocated pinned host buffers (`pin_memory=True`) and transfer with `non_blocking=True` on the engine stream.

## 3. Variable-length audio batching & dynamic shapes

- **Sort by length ascending** inside each decode signature group `(use_lm, beam_width, language)`.
- Admit pieces while `max_len_in_batch * (len(batch) + 1) <= budget_samples` (`budget = min(batch_seconds, subbatch_seconds) * sample_rate`).
- Keep `subbatch_seconds` bounded so interactive live steps preempt bulk file uploads at sub-batch granularity.
- **Length bucketing**: when enabling `torch.compile` or CUDA Graphs, pad pieces up to fixed buckets (for example `1s, 2s, 4s, 8s, 15s, 30s`) to prevent constant recompilation/graph-capture thrash.
- Do not enable `torch.compile(dynamic=True)` blindly on `gemma4_audio`: benchmark TTFT (time to first token), P95 latency, and cold-start time against eager mode first.

## 4. Memory hygiene & VRAM budgeting

- Bound `MAX_INFLIGHT_REQUESTS` because decoded float32 waveforms live in host RAM while queued (`200 MB` upload can expand heavily after FFmpeg decode to 16 kHz float32).
- Never store references to CUDA output tensors in request objects, exception tracebacks, or logs; convert to Python `str` / plain dataclasses before returning from `EngineCore`.
- Account for peak VRAM explicitly: `weights + activations(max_batch_samples) + CUDA workspace + optional VAD/diarization models`. Never assume `torch.cuda.empty_cache()` fixes an architectural OOM; call it only on rare recovery paths, never per request.

## 5. Multi-model Hugging Face loading on GPUStack

- GPUStack downloads the repo to `{{model_path}}` (often read-only) and passes it to the server.
- Always detect checkpoint layout from files on disk (`config.json` + `units.json` + `model.safetensors` vs `*.pt`), never from hardcoded repo names.
- Never write cache files inside `{{model_path}}`. Use `HF_HOME` / `ONNX_CACHE_DIR` for writable caches.
- Pass `HF_TOKEN` cleanly when loading gated repos (`qnguyen3/QUAN-Transcribe-1.0`, `google/embeddinggemma-2`).

## 6. Profiling checklist

1. Measure **end-to-end vs model time** first (`queue_wait_ms`, `decode_audio_ms`, `vad_ms`, `model_ms`, `rtf`).
2. Use `torch.profiler.profile(activities=[CPU, CUDA])` on one representative bucket to confirm whether the bottleneck is Python overhead, D2H/H2D copy, kernel launch latency, or compute.
3. Use `py-spy` or `cProfile` when the CPU/event loop saturates under concurrency.
4. Inspect `torch.cuda.max_memory_allocated()` and `torch.cuda.memory_summary()` when tuning `batch_seconds` and `subbatch_seconds`.
