# SGLang research: what transfers to a CTC whole-piece engine

Conclusion: SGLang confirms our engine shape and adds four transferable ideas: an overlap
scheduler that prepares the next batch while the GPU runs the current one, a bounded waiting
queue that sheds with 503 and can evict the lowest-priority queued request, a wait timeout
that aborts stale queue entries, and a metrics set built around queue depth, running count,
and time to first token. Everything that depends on the KV cache or on step-level iteration
does not transfer: RadixAttention prefix reuse, token-level continuous batching, and the KV
pool with retraction. Next action: adopt the overlap idea for the next sub-batch gather, and
add the queue-time and shed metrics.

## 1. Sources

All accessed 2026-12-27. SGLang version studied: v1.0.1, released 2026-12-22 (GitHub API).
Docs live at docs.sglang.io (Mintlify). Source files read from the `main` branch on GitHub.

- SGLang welcome page: https://docs.sglang.io/
- Docs index: https://docs.sglang.io/llms.txt
- Server arguments (schedule policies, priority scheduling, overlap flags, queue caps):
  https://docs.sglang.io/docs/advanced_features/server_arguments.md
- Hyperparameter tuning (queue depth guidance, schedule conservativeness, retraction):
  https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning.md
- Production metrics: https://docs.sglang.io/docs/references/production_metrics.md
- Observability (logging, request dump and replay, crash dump):
  https://docs.sglang.io/docs/advanced_features/observability.md
- Session-aware radix cache: https://docs.sglang.io/docs/advanced_features/session_radix_cache.md
- Radix cache eviction policies: https://docs.sglang.io/docs/advanced_features/radix_eviction_policy.md
- Scheduler source (`main`, 9059 lines):
  https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py
- Schedule planner source (`main`, policy rankers):
  https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_policies/planner.py
- Detokenizer manager source (`main`):
  https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/detokenizer_manager.py
- v0.4 release blog, zero-overhead batch scheduler (2024-12-04):
  https://lmsys.org/blog/2024-12-04-sglang-v0-4
- Faster overlap mode scheduler, PR #1738 (merged 2024-12-02):
  https://github.com/sgl-project/sglang/pull/1738
- RadixAttention paper, arXiv:2312.07104 (v2, 2024-06-06): https://arxiv.org/abs/2312.07104
- Release metadata: https://api.github.com/repos/sgl-project/sglang/releases/latest (v1.0.1)
- Third-party overlap scheduler walkthroughs (used for cross-checks only):
  https://aiengineeringfromscratch.com/manual-sglang-101/the-overlap-scheduler and
  https://pinghaoyang.com.cn/articles/insights/posts/sglang-overlap-scheduler

Note on names: the task brief says "TokenizedRunner". No class with that name exists in
`main`. The frontend process is `TokenizerManager`, which produces `TokenizedGenerateReqInput`
objects for the scheduler. This note uses the real names.

## 2. Architecture notes

### 2.1 Process layout and the frontend/engine split

SGLang splits serving into separate processes connected by ZeroMQ IPC:

- HTTP server process: accepts requests, streams responses.
- TokenizerManager process: tokenizes text, runs multimodal preprocessing, enforces input
  length limits, tracks live request state (`rid_to_state`), and fans tokenized requests out
  to the scheduler.
- Scheduler process: one per tensor-parallel rank. Owns the model worker, the waiting queue,
  the running batch, and the radix cache. This is the only process that touches the GPU.
- DetokenizerManager process: converts token ids back to text incrementally and sends the
  strings back to the TokenizerManager, which pushes deltas to the client.

The split keeps tokenization and detokenization off the scheduler's hot loop. The
DetokenizerManager keeps a bounded state table (`SGLANG_DETOKENIZER_MAX_STATES`) of
per-request decode state, batch-decodes rows grouped by their decode flags, trims matched
stop strings, and drops state when a request ends outside the output stream. An experimental
Rust frontend (`SGLANG_RUST_SERVER=1`) replaces the Python HTTP and tokenizer processes and
adds explicit stage queues (see 2.6).

Mapping to us: our `EngineCore` is the scheduler process role only. We do tokenization-free
work (audio in, text out), so there is no tokenizer or detokenizer process to mirror. The
transferable part is the discipline: the model-owning loop never does frontend work, and
output conversion happens in a separate stage that can lag without stalling the model.

### 2.2 The scheduler: policies, prefill/decode split, budgets

The normal loop (`event_loop_normal`) is four steps per iteration: ingest requests,
`get_next_batch_to_run`, `run_batch`, `process_batch_result`. This is the same shape as our
`EngineCore` loop: collect, schedule, dispatch, settle.

Queue ordering is a pluggable policy (`--schedule-policy`): `fcfs` (default), `lof`, `lpm`
(longest prefix match), `hrrn`, `shortest-prefill-first`, `uniboost`, `dfs-weight`, `random`,
`routing-key`. Each policy is a ranker in `schedule_policies/planner.py`. `uniboost` gives
each request a bounded boost that decays with wait, so long requests keep their place and are
not starved. `shortest-prefill-first` admits short prompts first with aging and age caps so
nobody waits unboundedly.

Prefill and decode are separate batches. `get_next_batch_to_run` first merges the previous
prefill batch into the running batch, then `get_new_batch_prefill` admits waiting requests
into the remaining budget through a `PrefillAdder`. The budget is `max_prefill_tokens` plus
the chunked-prefill size, minus a reservation for future decode tokens. The reservation is
`new_token_ratio` times the estimated remaining output length per request; the ratio starts
at 0.7 times `schedule_conservativeness` and decays over 600 steps. Prefill runs first when
possible; otherwise the decode batch runs. `--enable-mixed-chunk` mixes prefill and decode in
one batch. Chunked prefill splits a long prompt across steps and resumes it with a floor of
tokens reserved for waiters.

Mapping to us: our budget is samples, not tokens, and our cost is exact (a piece's padded
length is known upfront), so there is no `new_token_ratio` reservation to guess. Our
signature grouping plus length-sorted packing is the admission filter; SGLang's
"skip without blocking" (a request that does not fit is left in the queue, the scan continues)
is already covered by our sub-batch packing. The one idea worth stealing is the prefill
delayer: SGLang can defer a prefill briefly so small fragments batch together
(`--prefill-delayer-queue-min-ratio`). Our coalescing window already does exactly this for
audio pieces. No change.

### 2.3 Priority scheduling and preemption

Priority is a flag, not a policy value: `--enable-priority-scheduling` works with `fcfs`,
`lof`, `lpm`, `shortest-prefill-first`, `uniboost`, `dfs-weight`, `random`, and
`routing-key`. Higher priority integer values are scheduled first by default;
`--schedule-low-priority-values-first` flips the direction. In v1.0.1 the old
`--schedule-policy priority` value was removed because it was never implemented.

Preemption is on by default for priority scheduling. An incoming request preempts running
requests only when its priority beats them by at least `--priority-scheduling-preemption-threshold`
(default 10). When the KV pool is full, `retract_decode` retracts requests back to the
waiting queue; `--retraction-policy` picks the victims by length (default) or by priority.
The `new_token_ratio` is raised after a retraction to make the scheduler less greedy.

Mapping to us: our two strict classes (interactive, bulk) are the coarse version of this.
The transferable pieces are the preemption threshold (only jump the queue when the gap is
real) and the victim choice under pressure (evict the least preferred, not the newest). Our
requeue-on-preemption already matches SGLang's "retracted requests go back to the queue head"
behavior.

### 2.4 The overlap (zero-overhead) scheduler

The overlap scheduler is the default since v0.4 (2024-12-04) and is turned off with
`--disable-overlap-schedule`. The idea, from the v0.4 blog: an unoptimized engine can spend
half its time on CPU overhead, so the scheduler runs one batch ahead and prepares all the
metadata for the next batch while the GPU computes the current one. The blog reports 1.1x
throughput; PR #1738 reports 10% even with the radix cache off. The idea came from NanoFlow.

In current `main`, `event_loop_overlap` keeps a deque of in-flight steps. Each iteration:
ingest requests, optionally process the last batch's result early (for prefill TTFT),
schedule the next batch, launch `run_batch` asynchronously on the forward stream, then pop
and process the previous batch's result. The CPU schedules batch N+1 while the GPU runs
batch N. Since PR #11210 (October 2025) this uses two CUDA streams in one thread instead of
a separate thread. Next-batch input tokens are relayed through future buffers
(`resolve_forward_inputs`), and CUDA events and write-after-read barriers keep the streams
consistent. The cost is complexity: every piece of state has four moments (planned,
launched, materialized, committed), and overlap is disabled for back-to-back prefills to
protect the first batch's TTFT.

Mapping to us: this is the single strongest transfer. Our scheduler blocks inside `RunBatch`
for the whole forward pass, so the next sub-batch's gather happens after the forward, not
during it. A helper that copies samples into the staging buffer while the forward runs does
not touch the model, so the one-owner invariant holds. It only pays when the forward is long
enough to hide the copy; a 30 s piece forward is hundreds of ms, so likely yes. Measure the
gather cost first.

### 2.5 RadixAttention and prefix caching

RadixAttention (arXiv:2312.07104) keeps a radix tree of KV cache blocks keyed by token
prefixes. A new request matches the longest cached prefix and reuses those blocks instead of
recomputing them. Eviction policies score evictable leaves: `lru` (default), `lfu`, `slru`
(probation then protected segment), `priority` (lowest-priority request's prefixes first),
`tlru` (tail-optimized for TTFT budgets), `state_cost` (recurrent-state checkpoints), and
`joint_lru` (hybrid full/sliding-window pools). A session-aware mode protects KV referenced
by active multi-turn sessions. In-batch prefix caching deprioritizes a waiting request that
shares an uncached prefix with another waiting request, so the leader computes the prefix
once. The cache hit rate is exported as `sglang:cache_hit_rate`.

Mapping to us: no KV cache means no token-prefix reuse. A piece's audio is not a prefix of
another piece's audio in any reusable sense. The only analog is a transcript cache keyed by
(audio hash, decode signature), which `docs/rules/engine.md` already says to skip without a
measured win. The eviction-policy menu and the "rank the queue by how much work is already
done" idea are interesting for that future cache, not for the encoder.

### 2.6 Admission control and backpressure

SGLang has three admission layers:

- Waiting queue cap: `--max-queued-requests` (default None, unbounded). When full,
  `_abort_on_queued_limit` rejects the incoming request with HTTP 503 and the message "The
  request queue is full." With priority scheduling on, a strictly higher-priority incoming
  request evicts the least-preferred queued request instead (ties break by later queue entry).
- Wait timeout: `SGLANG_REQ_WAITING_TIMEOUT` aborts any request that has waited longer than
  the deadline, so stale queue entries do not pile up.
- Running cap and KV pool: `--max-running-requests` caps concurrent running requests;
  `--max-running-requests-cap` is a runtime SLO cap. When the KV pool fills, `retract_decode`
  sends requests back to the waiting queue and raises `new_token_ratio`.

The Rust frontend adds per-stage bounded queues (intake, tokenizer, multimodal, scheduler)
and sheds with 503 when a stage queue is full (`sglang:frontend_queue_full_total`). The
hyperparameter tuning page says a healthy `#queue-req` is 100 to 2000 and that a queue that
grows without bound increases scheduling overhead.

Mapping to us: we are stricter than SGLang's default. Our queues are always bounded and shed
with `503` plus `Retry-After`; SGLang's queue cap is off by default. What we should copy is
the priority eviction (when the queue is full and an interactive piece arrives, drop the
lowest-priority bulk piece instead of the interactive one), the wait timeout, and the
honesty of the queue metrics. Our pool exhaustion should keep shedding with 503 rather than
retracting, because a piece has no partial state to keep.

### 2.7 Streaming output

Streaming is a property of the output path, not the scheduler. The scheduler's output
streamer sends `BatchTokenIDOutput` to the detokenizer every step; the detokenizer decodes
incrementally and sends `BatchStrOutput` back; the TokenizerManager pushes deltas to the
client's async queue; the HTTP layer emits SSE. TTFT is measured from request creation in the
API server to the first token, and for streaming requests it ends when the first output
arrives after detokenization.

Mapping to us: our SSE partials come from the interactive path and already match this
shape. The scheduler does not need to know about streaming. No change.

### 2.8 Metrics and observability

With `--enable-metrics`, SGLang exports Prometheus metrics:

- Gauges: `num_running_reqs`, `num_queue_reqs`, `token_usage` (KV utilization),
  `cache_hit_rate`, `gen_throughput`.
- Histograms: `time_to_first_token_seconds`, `e2e_request_latency_seconds`,
  `request_time_per_output_token_seconds` (TPOT), `inter_token_latency_seconds`, split by
  `is_streaming`.
- Counters: `prompt_tokens_total`, `generation_tokens_total`.
- Frontend: `frontend_queue_depth` by stage, `frontend_queue_full_total` (503 sheds).
- Estimated MFU counters under `--enable-mfu-metrics`.

Plus request dump and replay for benchmarking, and crash dumps with CUDA coredumps.

Mapping to us: our `/metrics` has `batches_run`, `pieces_run`, `jobs_run`, `queued_pieces`,
`queued_interactive`, `shed`, `avg_batch_size`, p50/p95 latency, `model_seconds`. Gaps
versus SGLang: a queue-time histogram (we record total latency, not the wait component),
running vs waiting gauges per class, and a shed counter split by reason. The TTFT analog for
us is time from piece enqueue to first output text (interactive partial, or bulk final).

## 3. Concept mapping table

| SGLang concept | Applies to CTC ASR? | Verdict |
|---|---|---|
| Overlap scheduler (schedule N+1 during forward N) | Yes | Adopt. Pre-pack the next sub-batch during the forward. Measure gather cost first. |
| Zero-overhead claim (hide CPU behind GPU) | Yes, adapted | Our CPU work is gather and pack, not token sampling. Likely win on long pieces. |
| Frontend/engine process split | Shape yes, processes no | Already mapped: one process, worker threads. Keep. |
| TokenizerManager / DetokenizerManager | No | We have no tokenizers. Keep output conversion off the model loop. |
| Schedule policies (fcfs, lpm, hrrn, shortest-first, uniboost) | Partially | No prefix cache, so lpm and friends are moot. The bounded-boost anti-starvation idea maps to bulk aging. Optional. |
| Priority scheduling flag + preemption threshold | Yes | Two classes cover today. Per-request integer priority with a threshold is the optional extension. |
| Retraction on KV full | No | No KV. Pool exhaustion sheds with 503 instead of retracting. Keep. |
| RadixAttention prefix reuse | No | No KV, no token prefixes. Skip. Future transcript cache only. |
| Radix eviction policies (lru, lfu, slru, priority, tlru) | No for KV | Useful menu only if a transcript cache is ever built. |
| In-batch prefix caching (leader runs, followers wait) | No | Skip. |
| Continuous batching (per-step admission) | No for tokens; yes for whole pieces | Coalescing window plus packing is the analog. Keep. |
| Chunked prefill | No | Pieces are already chunks from the audio layer. Skip. |
| Prefill delayer (coalesce small fragments) | Yes | Our coalescing window already does this. Keep. |
| new_token_ratio reservation | No | Our piece cost is exact. No reservation needed. |
| Bounded waiting queue + 503 shed | Yes | Already exists and is stricter than SGLang's default (off). Keep. |
| Priority eviction of queued requests when full | Yes | Add. Interactive arrival evicts the lowest-priority bulk piece. |
| Wait timeout (abort stale queue entries) | Yes | Add. Bound per-piece wait, report with the shed counter. |
| Streaming output path | Yes | SSE partials via the interactive path. Already mapped. |
| Metrics: queue depth, running count, TTFT, TPOT | Yes | Add queue-time histogram, per-class running/waiting gauges, shed-by-reason counter. |
| Request dump and replay | Low value | Skip for now. |
| Watchdog, invariant checker, crash dump | Low value | Skip. |
| PD disaggregation, DP attention, speculative decoding | No | Single model, single GPU class. Skip. |

## 4. Recommendations, prioritized

### 4.1 Overlap: pre-pack the next sub-batch during the forward

- Problem: the scheduler blocks inside `RunBatch` for the whole forward. The next sub-batch's
  gather happens after the forward, so inter-sub-batch gaps include the full copy cost.
- SGLang idea: `event_loop_overlap` schedules and launches batch N+1 while batch N runs on
  the GPU. The CPU work is hidden behind GPU compute.
- Design: after packing, hand the next sub-batch to a helper that gathers its pages into the
  staging buffer. The scheduler waits for the helper, then launches. The helper never touches
  the model, so the one-owner invariant holds. Handle requeue and cancellation of the
  pre-packed batch.
- Risk: medium. Staging buffer reuse needs care. Marked likely a win, unverified. Measure the
  gather cost before building it.

### 4.2 Queue-time, running, and shed metrics

- Problem: `/metrics` cannot answer "why is latency growing". There is no time-in-queue, no
  per-class running/waiting split, and the shed counter has no reason breakdown.
- SGLang idea: `num_queue_reqs`, `num_running_reqs`, and the TTFT histogram are the primary
  saturation signals.
- Design: add a queue-time histogram (enqueue to dispatch start), `queued_interactive` and
  `queued_bulk` already exist as gauges, add `running_interactive` and `running_bulk`, and
  split `shed` by reason (queue full, pool exhausted, wait timeout). All additive, all read
  under the existing mutex.
- Risk: low.

### 4.3 Priority eviction when the queue is full

- Problem: when the queue is full, a new interactive piece is shed like any other. The queue
  already holds bulk pieces that could be dropped instead.
- SGLang idea: `_abort_on_queued_limit` evicts the least-preferred queued request when the
  incoming request has strictly higher priority.
- Design: on shed of an interactive piece, if the queue holds bulk pieces, drop the
  lowest-priority (or longest-waiting) bulk piece and admit the interactive one. Count the
  eviction separately.
- Risk: low. Changes fairness only under pressure.

### 4.4 Wait timeout for queued pieces

- Problem: a piece at the tail of a deep queue can wait minutes with no feedback.
- SGLang idea: `SGLANG_REQ_WAITING_TIMEOUT` aborts requests that waited too long.
- Design: optional per-job `MaxWait`. When a piece's wait exceeds it, fail with `ErrBusy` so
  the client can retry later. Decide whether requeued pieces accrue fresh wait or keep their
  original deadline.
- Risk: medium. Interacts with preemption requeues. Needs the policy decision before code.

### 4.5 Per-request priority inside bulk (optional)

- Problem: all bulk pieces are equal. A short urgent piece waits behind a deep queue.
- SGLang idea: integer priority with a preemption threshold and a bounded boost (uniboost)
  so long pieces are not starved.
- Design: add a `Priority int` field to `job`. Pack within a signature group sorted by
  `(priority, length)`. Interactive stays class 0. Default priority 0 preserves today.
- Risk: low.

### 4.6 What not to build

- RadixAttention or any token-prefix cache: no KV, no reusable prefixes.
- Token-level continuous batching: a piece has one forward pass and no step to rejoin.
- KV pool with retraction: shed with 503 instead, a piece has no partial state.
- Chunked prefill of pieces: pieces are already chunks from the audio layer.
- The prefill delayer: the coalescing window already coalesces.
- Multi-process frontend split: one process with worker threads is correct for stdlib-only.
