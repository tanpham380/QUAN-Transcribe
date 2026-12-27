# Engine rebuild research: production inference engines and what the Go engine should adopt

Studied: vLLM (primary), TensorRT-LLM, HuggingFace TGI, Speaches, whisper.cpp serving.
Date: 2026-12-26. vLLM version studied: `main` branch, latest release v0.36.0 (published 2026-12-25).

## 1. Conclusion

The rebuild should keep the current shape, which already matches vLLM where vLLM matters: one model-owning goroutine, a bounded waiting queue that sheds with `503`, two priority classes, sub-batch preemption, signature grouping, and a paged sample pool. The rebuild should adopt five things from vLLM that transfer cleanly to a CTC model: cancellation of work whose caller is gone, queue-time and preemption metrics, a pool sized to the queue so backpressure is honest, a `Retry-After` derived from queue depth, and a hot-path gather that does not allocate per piece. The rebuild should skip everything that depends on the KV cache or on step-level iteration: prefix caching, swap-based preemption, chunked prefill of pieces, token budgets per step, structured-output grammar waiting, and the multi-process EngineCore split. vLLM does not bound per-request wait time at all; our bounded queue with an honest `503` is stricter and is the right choice for this server.

## 2. Sources

All accessed 2026-12-26.

- vLLM docs welcome page: https://docs.vllm.ai/en/latest/
- vLLM architecture overview: https://docs.vllm.ai/en/latest/design/arch_overview
- vLLM V1 guide: https://docs.vllm.ai/en/latest/usage/v1_guide
- vLLM EngineCore source (`main`): https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/core.py
- vLLM scheduler source (`main`, ~4550 lines): https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py
- vLLM request queue source (`main`): https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/request_queue.py
- vLLM optimization page (preemption, chunked prefill): https://docs.vllm.ai/en/stable/performance/optimization
- vLLM automatic prefix caching: https://docs.vllm.ai/en/stable/features/automatic_prefix_caching
- vLLM metrics design doc (v0.24.0 path; the latest path was not verified): https://docs.vllm.ai/en/v0.24.0/design/metrics
- vLLM paper (PagedAttention, SOSP 2023): https://arxiv.org/abs/2309.06180
- vLLM release metadata: https://api.github.com/repos/vllm-project/vllm/releases/latest (v0.36.0, 2026-12-25)
- TensorRT-LLM, paged attention and in-flight batching: https://nvidia.github.io/TensorRT-LLM/features/paged-attention-ifb-scheduler.html
- TensorRT-LLM PyTorch scheduler docs: https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/torch/scheduler.md
- TGI docs index (maintenance mode notice): https://huggingface.co/docs/text-generation-inference/en/index
- TGI router and queueing deep dive: https://huggingface.co/blog/martinigoyanes/llm-inference-at-scale-with-tgi
- Speaches configuration: https://speaches.ai/configuration
- whisper.cpp server behavior, third-party observation: https://www.bigiron.cc/guides/whisper-cpp-server-as-an-openai-compatible-transcription-endpoint

## 3. vLLM architecture notes

### 3.1 Process architecture and the EngineCore loop

vLLM splits serving into three process roles ([architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview)):

- API server process: HTTP, tokenization, detokenization, SSE streaming.
- EngineCore process: one per data-parallel rank. Runs the scheduler and the KV cache manager.
- GPU worker processes: one per GPU. Run the forward pass.

EngineCore is "the inner loop of vLLM's Engine" ([core.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/core.py)). Its busy loop is three steps per iteration:

1. `_process_input_queue`: drain client requests and aborts from the input queue.
2. `step`: call `scheduler.schedule()`, dispatch `execute_model(non_block=True)`, wait for the output, call `scheduler.update_from_output()`.
3. Push `EngineCoreOutputs` onto the output queue; the frontend turns them into streamed tokens.

On a single GPU the worker runs inside the EngineCore process (`UniProcExecutor`). With pipeline parallelism, a bounded batch queue (`max_concurrent_batches`) lets scheduling and execution overlap. An async-scheduling option schedules the next step while the current one runs. Shutdown has two modes: abort immediately, or drain with a timeout. A watchdog feeds the loop and an idle callback reports when the engine goes quiet.

Mapping to us: our `scheduler.Core.loop` is the same shape (collect, dispatch, settle). We run everything in one process with goroutines, which is correct for stdlib-only and a single model. The drain-vs-abort shutdown choice and the abort queue are the two pieces we lack.

### 3.2 The scheduler: one token budget, no phases

The scheduler ([scheduler.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)) has no prefill phase and no decode phase. Each request carries `num_computed_tokens` and a total token count. Every step assigns tokens so computed tokens catch up to the total. This one mechanism covers chunked prefill, prefix caching, and speculative decoding ([source comment in `schedule()`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)).

Per step the scheduler works with two budgets:

- `token_budget` (`max_num_scheduled_tokens`): total tokens one step may process.
- `input_budget` (`max_num_batched_tokens`): total input tokens, a separate cap.

It also caps the number of concurrent requests (`max_num_seqs`, and a separate `max_num_active_reqs` for admission).

Order within a step: schedule RUNNING requests first, then admit WAITING requests into whatever budget is left. When chunked prefill is on (the V1 default), decode requests are batched before any prefill, and a prefill that does not fit is chunked to the remaining budget ([optimization docs](https://docs.vllm.ai/en/stable/performance/optimization)).

A request that cannot be scheduled is skipped, not blocking. The scan continues with the next request. The source says this explicitly: doing `continue` instead of `break` means the scheduler does not strictly follow FCFS.

Mapping to us: our budget is in samples, not tokens: `min(BatchSeconds, SubbatchSeconds) * SampleRate`. Our "running" state is transient: one sub-batch in flight. Our waiting queue is a slice snapshotted whole per dispatch, then sorted by length and packed. The skip-without-blocking pattern is already covered by packing, because a piece that does not fit starts a new sub-batch instead of stalling the batch.

### 3.3 Waiting and running queues, and scheduling policies

The waiting queue is a pluggable `RequestQueue` ([request_queue.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/request_queue.py)):

- `FCFSRequestQueue`: a deque, first in first out.
- `PriorityRequestQueue`: a heap ordered by `(priority, arrival_time)`. Smaller priority value runs first; ties break by arrival.
- `TalliedRequestQueue`: a metrics wrapper that reports requests entering and leaving.

vLLM also keeps side queues: `kv_holding_waiting` (requests holding KV blocks from async loads, drained first), `async_kv_waiting`, and `deferred_waiting` (skipped this step). Preempted requests are prepended back to the front of the waiting queue.

Mapping to us: we have two fixed classes (interactive, bulk) and preserve queue order within bulk. vLLM's per-request priority heap is the generalization we do not have. Its "prepend preempted work to the head" is exactly what our `requeue` does.

### 3.4 Continuous batching vs static batching

Static batching: collect N requests, run them together, wait for all to finish, then start the next batch. Short requests wait for the longest.

Continuous batching (also called in-flight or iteration-level batching): at every generation step, finished requests leave the batch and waiting requests join it immediately. The batch membership changes every step ([Anyscale blog cited by vLLM docs](https://docs.vllm.ai/en/latest/)). The win is GPU occupancy: the batch never drains to empty waiting for one slow request.

Mapping to us: a CTC piece has one forward pass and no incremental state, so there is no "step" a piece can rejoin mid-flight. The only batching available is putting several whole pieces into one padded forward pass. Our coalescing window (default 20 ms, `WINDOW_MS`) plus signature grouping plus length-sorted packing is the continuous-batching analog for whole pieces. We cannot do better without changing the model.

### 3.5 PagedAttention and the block manager

PagedAttention stores the KV cache (the per-layer key/value tensors an autoregressive model reuses across steps) in fixed-size blocks instead of one contiguous buffer per sequence ([paper](https://arxiv.org/abs/2309.06180)). The block manager (`KVCacheManager`) allocates blocks per request, tracks which blocks are free, evicts cached blocks by LRU under memory pressure, and supports prefix-cache hashing of block contents.

Mapping to us: our paged sample pool (`internal/scheduler/pool.go`) is the direct analog. Pages of 16000 samples, a free list, `Acquire`/`Release`. Two gaps versus vLLM:

- vLLM evicts and reuses under pressure; we shed with `ErrPoolExhausted`. Shedding is the right call for audio (no reuse value), but the pool must be sized so the queue cap, not the pool, is the binding constraint. See section 6, recommendation 1.
- vLLM exposes cache usage as a metric (`kv_cache_usage_perc`); we expose nothing about pool occupancy.

### 3.6 Preemption: recompute only, victim selection

When a running request cannot get KV blocks, vLLM preempts a victim and frees its blocks. V0 had two modes, swap (copy blocks to CPU) and recompute (discard and redo). V1 keeps recompute only ([optimization docs](https://docs.vllm.ai/en/stable/performance/optimization)). The preempted request goes back to the waiting queue with `num_computed_tokens = 0`, so it recomputes from scratch (a prefix-cache hit can save part of it).

Victim selection: under FCFS, the last running request. Under PRIORITY, the running request with the largest `(priority, arrival_time)`, i.e. the lowest priority.

Mapping to us: our preemption is the interactive class pushing queued bulk back to the queue head between sub-batches, always running at least one sub-batch per iteration so gathered work cannot livelock. That matches vLLM's "prepend to head, never starve" behavior. Swap does not apply: a piece has no state to swap, it is either running or queued.

### 3.7 Admission control and backpressure

vLLM's waiting queue inside the engine is unbounded. Admission is bounded by resources, not by a queue length:

- KV cache budget: when blocks run out, requests wait or running requests are preempted.
- `max_num_seqs`: caps concurrent running requests.
- The API server rejects requests that exceed `max_model_len` up front.

There is no "queue full, reject" path in the engine. vLLM does not bound per-request wait time. A request can wait arbitrarily long in the waiting queue. Operators see this through `vllm:request_queue_time_seconds` and the waiting gauge, and clients can abort. This answers the question in `docs/rules/engine.md`: vLLM bounds wait time by reporting it, not by capping it.

Our design is the opposite and is intentional: bounded queues, `ErrBusy` to `503` with `Retry-After`. Keep it. What we should copy is vLLM's honesty about the queue: depth, time-in-queue, and a retry hint that reflects the backlog.

### 3.8 Priority scheduling

`--scheduling-policy priority` swaps the FCFS deque for the priority heap. Requests carry an integer priority; the heap orders by `(priority, arrival_time)`. Preemption picks the lowest-priority running request as victim. There is no aging and no starvation guarantee for low priorities beyond arrival-time tie-breaks.

Mapping to us: two strict classes cover the live-vs-file split. A per-request priority inside bulk is available as an extension if a future workload needs it (for example a deadline field). Not needed today.

### 3.9 Chunked prefill

A long prompt is split into chunks that fit the token budget, and chunks interleave with decode steps ([optimization docs](https://docs.vllm.ai/en/stable/performance/optimization)). Two knobs: chunked prefill on/off, and `long_prefill_token_threshold`, which caps how much of the budget one prefill may take so it cannot starve others. Enabled by default in V1.

Mapping to us: pieces are already chunks. The audio layer (`SplitWithOffsets`, `CHUNK_SECONDS` default 30 s) cuts the waveform before the scheduler sees it. Splitting a piece across forward passes would change CTC semantics (the decoder needs the whole piece) and is not proposed. The batch-level analog of chunking is our sub-batch mechanism, which already exists. The "one long request must not eat the budget" idea is already handled by padded-cost packing: a long piece pads the whole batch to its length, so packing sorts ascending and admits while `len * (n+1)` fits.

### 3.10 Prefix caching

Automatic prefix caching (APC) hashes each KV block over all tokens before it and reuses the longest run of fully cached leading blocks for a new prompt with the same prefix ([APC docs](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching)). Cached blocks are evicted LRU. Hit rate is measured by `prefix_cache_hits / prefix_cache_queries`. Cache-aware admission can reorder the waiting queue by how much of a request is already cached.

Mapping to us: no KV cache means no prefix reuse. `docs/rules/engine.md` already says: do not invent a cache without a measured win. One analog exists and is worth measuring later: a result cache keyed by `(audio hash, decode signature)`. Live sessions re-decode overlapping trailing audio, and re-uploaded files repeat work. This is a transcript cache, not a KV cache. Verdict: skip for now, revisit with numbers.

### 3.11 Structured-output scheduling

When a request wants structured output (JSON schema, regex), vLLM compiles the grammar asynchronously. Until the grammar is ready the request sits in `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` and the scheduling scan skips it without blocking the queue. When ready, it is promoted to WAITING.

Mapping to us: no grammars in CTC decoding. The transferable pattern is "a request waiting on an async resource is skipped, never blocking". If a future feature needs an async resource (for example a language-model warmup), reuse this pattern.

### 3.12 Metrics and observability

vLLM exposes a Prometheus endpoint ([metrics design doc](https://docs.vllm.ai/en/v0.24.0/design/metrics)):

- Gauges: `num_requests_running`, `num_requests_waiting`, `kv_cache_usage_perc`.
- Histograms: `request_queue_time_seconds`, `time_to_first_token_seconds` (TTFT, time from arrival to first token), `inter_token_latency_seconds`, `e2e_request_latency_seconds`, `request_prefill_time_seconds`, `request_decode_time_seconds`.
- Counters: `prompt_tokens_total`, `generation_tokens_total`, `prefix_cache_queries`, `prefix_cache_hits`, preemption count.
- Engine events per request: `QUEUED`, `SCHEDULED`, `PREEMPTED`.

The queue-time histogram and the running/waiting gauges are the primary saturation signals.

Our `/metrics` today exposes: `batches_run`, `pieces_run`, `jobs_run`, `queued_pieces`, `queued_interactive`, `shed`, `avg_batch_size`, `p50/p95_latency_ms` (a 4096-entry ring), `model_seconds`. Gaps versus vLLM: time-in-queue (we record total latency, not the wait component), preemption count, pool occupancy, gather-window wait, and the batch-size distribution (the ring exists internally but only the average is exposed). See section 6, recommendation 3.

### 3.13 Streaming output

EngineCore pushes `EngineCoreOutputs` onto the output queue every step; the frontend streams deltas to the client as they arrive. Streaming is a property of the frontend, not the scheduler.

Mapping to us: SSE partials come from the live path (interactive re-decode of the trailing window). The scheduler already supports this through `Submit`. No change needed.

### 3.14 Overlap: async scheduling and the batch queue

With pipeline parallelism, vLLM keeps a bounded batch queue so the scheduler prepares the next batch while the current one executes. Async scheduling goes further and schedules the next step before the current one finishes. The goal is to hide CPU scheduling work behind GPU compute.

Mapping to us: our scheduler goroutine is blocked inside `RunBatch` for the whole forward pass, so nothing is prepared during it. The next sub-batch's gather (copying pages into the padded matrix) happens after the forward, and `Buf.Data()` allocates a fresh slice for every multi-page piece. This is the one place where vLLM's overlap idea transfers without touching the model: a helper goroutine can copy samples into a reusable staging buffer while the forward runs, because copying does not touch the model. Marked "likely" a win: it only pays off when forward passes are long enough to hide the copy. Measure first.

## 4. Other engines

### 4.1 TensorRT-LLM

In-flight batching: batching and scheduling happen dynamically at each step ([docs](https://nvidia.github.io/TensorRT-LLM/features/paged-attention-ifb-scheduler.html)). The PyTorch backend splits the scheduler in two ([scheduler docs](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/torch/scheduler.md)): a `CapacityScheduler` picks requests that fit the KV budget, then a `MicroBatchScheduler` picks from those, and the result is split into `context_requests`, `generation_requests`, and `paused_requests`. Budgets are `max_batch_size` and `max_num_tokens`. Packed tensors remove input padding. Preemption supports recompute or swap.

Worth stealing: the two-stage admission (check resource fit first, then order) and the explicit `paused_requests` state. Our pack already does fit-then-order in one pass, and our requeue is the paused state. Nothing new to adopt.

### 4.2 HuggingFace TGI

TGI splits a router (queueing, continuous batching) from the engine (forward passes). The router holds a waiting queue and adds requests to the running batch under a token budget, sized from a warmup phase that measures the hardware's real capacity (`MAX_BATCH_PREFILL_TOKENS`, `MAX_BATCH_TOTAL_TOKENS`) ([deep dive](https://huggingface.co/blog/martinigoyanes/llm-inference-at-scale-with-tgi)). TGI is now in maintenance mode ([docs index](https://huggingface.co/docs/text-generation-inference/en/index)).

Worth stealing: measure capacity instead of guessing it. Our `BatchSeconds` budget is a guess. A startup probe that times one forward pass at a few batch sizes would turn the budget into a measurement. Likely useful, unverified impact.

### 4.3 Speaches

Speaches (formerly faster-whisper-server) is a FastAPI server with an `ExecutorRegistry` routing requests to per-model managers. Models load lazily and unload after a TTL. `num_workers` controls parallel transcription; an optional faster-whisper batched mode exists ([config docs](https://speaches.ai/configuration)). There is no coalescing window, no priority, and no bounded-queue shed: requests are handled by FastAPI workers and inference is serialized per model instance.

Worth stealing: nothing structural. It confirms our coalescing window and priority classes are the differentiator over typical speech servers.

### 4.4 whisper.cpp serving

The whisper.cpp server has no cross-client request batching. `-p N` spawns N workers, each with its own context, processing one request at a time; concurrency queues ([third-party observation](https://www.bigiron.cc/guides/whisper-cpp-server-as-an-openai-compatible-transcription-endpoint), unverified against source).

Worth stealing: nothing. It confirms that single-owner serialization is the norm for speech servers, and our padded batch is the addition.

## 5. Concept mapping table

| vLLM concept | Applies to CTC ASR? | Verdict |
|---|---|---|
| EngineCore busy loop (drain, schedule, execute, update) | Yes | Already mapped: `Core.loop`. Keep. |
| Frontend / EngineCore / worker process split | Shape yes, processes no | Already mapped: one process, goroutines. Keep, stdlib-only. |
| Token budget per step | Yes, adapted to samples | Already exists: `BatchSeconds` budget. Keep. |
| Waiting + running queues | Partially | Waiting queue yes; "running" is one transient sub-batch. Already exists. |
| Continuous batching (per-step admission) | No for tokens; yes for whole pieces | Coalescing window + packing is the analog. Keep. |
| PagedAttention / block manager | Yes | Paged pool exists. Fix sizing and expose occupancy. |
| Prefix caching | No (no KV reuse) | Skip. Possible future transcript cache, needs measured win. |
| Preemption, recompute | Yes | Interactive preempts bulk between sub-batches, requeues at head. Keep. |
| Preemption, swap | No | No state to swap. Skip. |
| Priority scheduling (heap) | Yes | Two classes cover today; per-request priority is an optional extension. |
| Chunked prefill of prompts | No | Pieces are already chunks from the audio layer. Skip. |
| Sub-batch splitting (batch-level chunking) | Yes | Already exists. Keep. |
| Admission control, bounded queue, honest shed | Yes | Already exists and is stricter than vLLM. Keep; fix pool sizing so it is the binding constraint. |
| Wait-time bound per request | vLLM has none | Our bounded queue is the bound. Optional per-job deadline is an extension. |
| Structured-output grammar waiting | No | Skip; steal the skip-without-blocking pattern for future async resources. |
| Metrics: queue time, preemption count, cache usage | Yes | Partial. Add queue time, preemptions, pool occupancy, gather wait. |
| Streaming output | Yes | SSE partials via interactive path. Already mapped. |
| Async scheduling / batch queue overlap | Partially | Pre-pack next sub-batch during forward. Likely win, measure first. |
| Abort / cancellation propagation | Yes | Gap: disconnected callers' pieces still run. Add. |
| Shutdown drain vs abort | Yes | Gap: `Stop` aborts immediately. Optional drain. |
| Head-of-line skip in waiting scan | Yes | Already handled by length-sorted packing. Keep. |
| Watchdog, idle reporting | Low value | Skip. |
| LoRA / encoder / multimodal budgets | No | Skip. |

## 6. Recommended changes, prioritized

### 6.1 Size the pool to the queue, and make pool exhaustion a 503

- Problem: the pool and the queue disagree. `cmd/server/main.go` builds `NewPool(256)`: 256 pages of 16000 samples, so 256 seconds of audio total. A typical piece is `CHUNK_SECONDS = 30` s, which needs 30 pages. The arena therefore holds about 8 pieces of 30 s, while `MaxQueuedPieces` defaults to 256. Under load the pool exhausts at roughly 8 queued pieces, long before the queue cap bites. Worse, `ErrPoolExhausted` is a plain error, not a `*BusyError`, so `busyError` in `internal/api/server.go` renders it as `500 internal`, not `503 engine_busy`. The backpressure is real but dishonest: the wrong status, no `Retry-After`, and the queue cap never gets to speak.
- vLLM idea: the block manager's capacity is the admission constraint, and usage is exposed as `kv_cache_usage_perc`. Admission checks the budget before committing.
- Go design: two parts. (a) Wrap `ErrPoolExhausted` from `SubmitBulk` in a `*BusyError` so it sheds as `503` with `Retry-After`, matching `docs/rules/engine.md` which already says the pool sheds like the queue cap. (b) Derive pool capacity from config: `pages >= MaxQueuedPieces * ceil(ChunkSeconds * SampleRate / PageSize)`, or bound the queue by pages instead of pieces. Add `POOL_PAGES` as an env override. Expose `pool_live` and `pool_capacity` in `Stats`.
- Risk: low. A larger arena costs memory (256 pieces of 30 s needs 7680 pages, about 49 MB of float32). The wrap changes an error code clients may match on; check tests.

### 6.2 Cancel work whose caller is gone

- Problem: a bulk job whose caller disconnects (SSE client leaves, WebSocket closes, HTTP timeout) still occupies the model. Its pieces are decoded and the results are thrown away. Under load this is wasted capacity exactly when the server is busiest.
- vLLM idea: the abort queue is drained during model execution (`_process_aborts_queue` before `update_from_output`), and finished or aborted requests free their blocks immediately.
- Go design: add a cancel path. `SubmitBulk` takes a `context.Context` (or the job gets a `Cancel()` method). The scheduler checks the cancelled flag at dispatch and at `settle`: a cancelled piece is released back to the pool and skipped, and the job completes with `context.Canceled`. The API layer wires `r.Context()` into the call. Interactive jobs get the same treatment.
- Risk: low. Must guarantee pages are released exactly once and the job's `done` channel closes once. Test with the fake backend: cancel mid-queue, assert the piece never reaches `RunBatch` and the pool returns to baseline.

### 6.3 Queue-time, preemption, and pool metrics

- Problem: `/metrics` cannot answer "why is latency growing". There is no time-in-queue, no preemption count, no pool occupancy, no gather-wait time. The batch-size ring exists internally but only the average is exposed.
- vLLM idea: `request_queue_time_seconds` histogram, preemption counter, `kv_cache_usage_perc`, per-request `QUEUED`/`SCHEDULED`/`PREEMPTED` events.
- Go design: extend `Stats` and the ring bookkeeping: (a) queue time, the delta from `enqueued` to dispatch start, in the same ring style as latency; (b) `preempted` counter, incremented in `requeue`; (c) `pool_live` and `pool_capacity`; (d) `gather_wait_seconds`, how long `awaitCompanions` actually waited; (e) expose the batch-size distribution, at least min/max and the ring sum. All additive, all read under the existing mutex.
- Risk: low. Additive fields only. Keep the ring capped at 4096 as today.

### 6.4 Depth-derived Retry-After

- Problem: every shed returns `Retry-After: 1` regardless of backlog. A client retrying after 1 s against a queue draining 8 pieces per second just re-queues.
- vLLM idea: queue depth and queue-time metrics tell clients and operators how long the wait really is.
- Go design: estimate drain rate from recent history (`pieces_run` delta over `model_seconds` delta), then `RetryAfter = clamp(ceil(queued_pieces / drain_rate), 1, 30)`. Fall back to 1 when there is no history.
- Risk: low. The estimate is wrong under bursts; the clamp bounds the damage.

### 6.5 Stop the hot-path allocation in the gather

- Problem: `runBulk` calls `p.buf.Data()`, which allocates a fresh `[]float32` for every multi-page piece. Most 30 s pieces are multi-page (30 pages each), so every batch allocates per piece on the hot path, against the paged-pool invariant that the hot path allocates nothing per request.
- vLLM idea: packed input tensors are assembled once per step into reusable buffers, not per request.
- Go design: keep a scheduler-owned staging matrix sized to the current budget. Before each sub-batch, `Gather` each piece's pages into rows of the staging buffer and pass those rows to `RunBatch`. The buffer is reused across batches. If the `RunBatch` contract must stay `[][]float32`, hand it slices of the staging buffer and document that the backend must not retain them.
- Risk: medium. Changes the ownership contract of the slices passed to the backend. The fake backend and the ONNX backend must both copy, not retain. Test that two consecutive batches with different pieces do not alias.

### 6.6 Overlap: pre-pack the next sub-batch during the forward pass

- Problem: the scheduler goroutine is blocked inside `RunBatch` for the whole forward pass. Nothing is prepared while the model runs, so inter-sub-batch gaps include the full gather cost.
- vLLM idea: async scheduling and the pipeline batch queue hide CPU work behind GPU compute.
- Go design: after packing, hand the next sub-batch to a helper goroutine that gathers its pages into the staging buffer from 6.5. The scheduler goroutine waits for the helper, then launches. The helper never touches the model, so the one-owner invariant holds. Only worth doing when forward passes are long enough to hide the copy; measure the gather cost first.
- Risk: medium. The helper must handle requeue and cancellation of the pre-packed batch. Staging buffer reuse needs the same care as 6.5. Marked likely a win, unverified.

### 6.7 Per-request priority within bulk (optional)

- Problem: all bulk pieces are equal. A short urgent piece can wait behind a deep queue of long pieces.
- vLLM idea: `PriorityRequestQueue`, a heap ordered by `(priority, arrival_time)`.
- Go design: add a `Priority int` field to `job`. Pack within a signature group sorted by `(priority, length)`. Interactive stays class 0 and keeps its current path. Default priority 0 preserves today's behavior.
- Risk: low. Changes fairness only when priorities differ. Needs a test that a high-priority piece jumps the queue.

### 6.8 Graceful drain on Stop (optional)

- Problem: `Stop` fails every queued job with `BusyError` immediately. Queued work is abandoned even when the server could finish it in a second.
- vLLM idea: shutdown mode abort versus drain with a timeout.
- Go design: `StopWithContext(ctx)`: keep dispatching until the context is done or the queues are empty, then fail the rest. Wire the signal handler's 10 s shutdown window to it.
- Risk: low. The shutdown path is easy to test with the fake backend.

### 6.9 Per-job wait budget (optional, needs a policy decision)

- Problem: a piece at the tail of a deep queue can wait minutes with no feedback. It either runs eventually or the queue sheds it, but the client learns nothing in between.
- vLLM idea: none directly. vLLM does not bound wait time; it reports queue time and lets clients abort. The closest analog is the client-side abort.
- Go design: optional `MaxWait` per job. When a piece's wait exceeds it, fail with `ErrBusy` so the client can retry later. Decide whether requeued (preempted) pieces accrue fresh wait or keep their original deadline.
- Risk: medium. Interacts with the gather window and preemption requeues. Needs the policy decision before code.

## 7. Open questions for the repo owner

1. Pool sizing: should the pool be derived from `MaxQueuedPieces` and `ChunkSeconds` (6.1), or should the queue be bounded by pages instead of pieces? The current 256-page arena against a 256-piece queue cap is the mismatch.
2. Is `ErrPoolExhausted` meant to be a 503? `docs/rules/engine.md` says it sheds like the queue cap, but `internal/api/server.go` renders it as 500. Which is the contract?
3. Coalescing window: the default is 20 ms. Once the ONNX backend lands, what is a typical forward-pass time for one 30 s piece? If it is hundreds of ms, the window barely matters and the gather cost (6.5, 6.6) dominates. Measure before building 6.6.
4. Result cache: is a transcript cache keyed by `(audio hash, signature)` worth measuring for live sessions and re-uploaded files? `engine.md` says no cache without a measured win; this is the candidate.
5. Per-request priority inside bulk: is two classes enough forever, or does a deadline field need to exist now (6.7)?
6. Shutdown: should `Stop` drain within the signal window or keep aborting immediately (6.8)?
7. `SubbatchSeconds` defaults to 0, so there is no sub-batch cap and one sub-batch can be the whole 600 s budget. Is that intended for production, or should it be set (for example 30 s) to bound preemption granularity?
8. Cancellation: should a cancelled piece still count against the queue cap while it is queued, or be released immediately (6.2)?