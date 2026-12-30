"""The engine core: the one thread that owns the model.

Why this exists
---------------
The model is not re-entrant. A forward pass mutates shared buffers, and on CUDA
concurrent kernels would fight for the same memory. So exactly one thing may be
talking to the model at a time. The question is *what* enforces that, and the
answer used to be a lock: every request grabbed a global ``RLock`` for the
duration of its decode. That is correct but it has three problems that only show
up under real load.

* **A long request holds the lock for its whole decode.** A ten-minute file is
  ~20 pieces; a microphone session that wants to decode one 0.48 s step has to
  wait for all of them. Head-of-line blocking, felt worst by the one caller who
  cares most about latency.
* **No priority.** A live microphone step and a bulk file upload queue behind
  each other in whatever order the OS happened to wake their threads. There is
  no way to say "this step is interactive, that piece is not".
* **No backpressure.** Threads pile up on the lock without bound. When the
  server is saturated the only feedback is that everything gets slow, and
  latency grows without limit until the client gives up.

This module replaces the lock with a *scheduler*. One dedicated thread runs a
loop, and only that thread ever touches the model. Callers from any thread hand
it work through :meth:`EngineCore.submit` (a single callable, run to completion
on the model thread) or :meth:`EngineCore.submit_bulk` (audio pieces that the
core is free to coalesce). Because the core is the sole owner, there is no lock
to hold across a request and therefore no head-of-line blocking.

Scheduling
----------
Two classes of work, in strict priority order:

* **interactive** — one callable, run immediately, never delayed to batch. This
  is a streaming step (:class:`app.engine.LiveSession.accept`) or a flush.
  Superseding a live decode by a few milliseconds is the whole point of the
  priority.
* **bulk** — audio pieces submitted by ``transcribe()``. The core waits a short
  window (``window_ms``) for near-simultaneous pieces, groups them by *decode
  signature*, sorts by length and greedily packs them into sub-batches under
  the same padded-cost budget the library uses. This is what makes N concurrent
  requests share one launch instead of paying for N.

Interactive work preempts bulk work at sub-batch granularity: the core checks
for interactive jobs before each sub-batch and, if any arrived, pushes the rest
back to the head of the queue and loops. At least one sub-batch always runs per
iteration, so gathered work can never be starved into livelock.

Backpressure
------------
The bulk queue is bounded (``max_queued_pieces``). When it is full,
:meth:`EngineCore.submit_bulk` raises :class:`EngineBusyError` instead of
parking another thread; the HTTP layer turns that into a ``503`` whose
``Retry-After`` is derived from the backlog and the recent drain rate, clamped
to 1..30 s. That converts an unbounded latency growth into a fast, honest
refusal — the single most important property for keeping a saturated server
usable.

Cancellation and shutdown
-------------------------
A caller whose client disconnected calls :meth:`EngineCore.cancel`: queued
pieces are dropped at the next dispatch and an in-flight piece is discarded at
settle, so the model never works for a caller that is gone. ``stop()`` drains
queued work for ``drain_seconds`` before failing the remaining waiters, so a
restart does not throw away a second of finished work.

What this is *not*
------------------
vLLM's engine core and this share a shape — one owner of the model, a frontend
that submits and awaits — but not a strategy. vLLM schedules *tokens* across
steps with a KV cache so that an autoregressive decode can interleave many
sequences. QUAN-Transcribe is CTC: one forward pass per piece, no cache, no
incremental state across calls. So there is no continuous batching here, no
paged attention, no step-level iteration. The only reuse available is putting
several whole pieces into one padded forward pass, which is exactly what the
bulk path does.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Hashable
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

#: A decode signature: everything that changes *how* a piece is decoded.
#: Pieces are only ever coalesced into one forward pass when their signatures
#: are equal, because they would otherwise need different model behaviour.
Signature = Hashable

#: ``run(wavs, context) -> list[str]``. Called on the model thread only.
RunBatch = Callable[[list[np.ndarray], Any], list[str]]

#: How many recent job latencies to keep for percentile reporting.
_LATENCY_WINDOW = 4096


class EngineBusyError(RuntimeError):
    """Raised when the engine is saturated and shed the work.

    Callers should treat this as transient and retry, not as a bug. The HTTP
    layer maps it to a ``503`` with ``Retry-After``.
    """

    def __init__(self, message: str, *, retry_after: int = 1) -> None:
        super().__init__(message)
        #: Suggested wait before retrying, in seconds. Surfaced as ``Retry-After``
        #: so well-behaved clients back off instead of hammering a saturated
        #: server (openai-python reads exactly this header).
        self.retry_after = retry_after


class _CircuitBreaker:
    """Half-open circuit breaker over the model forward.

    Tracks consecutive forward failures (CUDA OOM, transient runtime errors).
    It never trips on client 400s or normal :class:`EngineBusyError` load
    shedding. At the threshold it opens for ``cooldown`` seconds; submissions
    then fail fast. After the cooldown exactly one half-open probe is allowed:
    success closes the circuit and resets the counter, failure re-opens it.
    """

    def __init__(self, threshold: int = 5, cooldown: float = 10.0) -> None:
        self.threshold = max(1, threshold)
        self.cooldown = max(0.0, cooldown)
        self.consecutive_failures = 0
        self.opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def open(self) -> bool:
        return self.opened_at is not None

    def allow(self) -> bool:
        """True when a forward may run: closed, or the half-open probe slot."""
        with self._lock:
            if self.opened_at is None:
                return True
            return time.monotonic() - self.opened_at >= self.cooldown

    def record_failure(self) -> None:
        with self._lock:
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.threshold:
                self.opened_at = time.monotonic()

    def record_success(self) -> None:
        with self._lock:
            self.consecutive_failures = 0
            self.opened_at = None

    def retry_after(self) -> int:
        if self.opened_at is None:
            return 1
        return max(1, math.ceil(self.cooldown - (time.monotonic() - self.opened_at)))


class _Piece:
    """One audio piece waiting for its turn through the model."""

    __slots__ = ("bias_words", "ids", "job", "ordinal", "stats", "text", "wav")

    def __init__(self, job: _Job, wav: np.ndarray, ordinal: int) -> None:
        self.job = job
        self.wav = wav
        #: Position within the owning job, so results can be reassembled in
        #: submission order even though pieces are decoded out of order.
        self.ordinal = ordinal
        self.text: str = ""
        #: Per-frame CTC argmax ids for this piece, filled only when the job
        #: asked for word-level timestamps. None otherwise.
        self.ids: list[int] | None = None
        #: Per-piece OpenAI ``prompt`` bias words, copied from the job context
        #: at submit time so coalesced pieces keep their own bias set.
        self.bias_words: frozenset[str] | None = None
        #: ``(avg_logprob, no_speech_prob)`` for this piece, filled by the
        #: engine's batch runner from the piece's frame logits. None when the
        #: job did not ask for confidence metadata.
        self.stats: tuple[float, float] | None = None


class _Job:
    """A unit of work submitted by one caller.

    A *bulk* job carries several pieces and may be split across sub-batches; it
    completes when its last piece does. An *interactive* job carries a single
    callable and completes when that callable returns.
    """

    __slots__ = (
        "call",
        "cancelled",
        "context",
        "done",
        "enqueued",
        "error",
        "ids",
        "interactive",
        "remaining",
        "result",
        "signature",
        "stats",
        "texts",
    )

    def __init__(
        self,
        *,
        call: Callable[[], Any] | None = None,
        signature: Signature | None = None,
        context: Any = None,
        pieces: int = 0,
    ) -> None:
        self.call = call
        self.signature = signature
        self.context = context
        self.interactive = call is not None
        self.texts: list[str | None] = [None] * pieces
        # Word-level timestamps ride alongside the texts. The engine's bulk
        # context is a 5-tuple whose fifth element is the flag; a job that asked
        # for words gets a parallel ids slot per piece, every other job leaves
        # it None. Any other context shape passes through without ids.
        word_ts = (
            isinstance(context, tuple) and len(context) >= 5 and context[4] is True
        )
        self.ids: list[list[int] | None] | None = [None] * pieces if word_ts else None
        # Confidence metadata (avg_logprob, no_speech_prob) rides alongside the
        # texts for every bulk piece, so verbose_json can report real values
        # instead of the 0.0 fallback. Interactive jobs carry no pieces.
        self.stats: list[tuple[float, float] | None] | None = (
            [None] * pieces if pieces else None
        )
        self.remaining = pieces
        self.result: Any = None
        self.error: BaseException | None = None
        self.cancelled = False
        self.done = threading.Event()
        self.enqueued = time.monotonic()

    def complete(self) -> None:
        """Mark the job finished once, recording how long it was in flight."""
        if self.done.is_set():
            return
        self.done.set()


class _LiveStep:
    """One live window step waiting to be decoded, batchable with its peers.

    A WebSocket microphone step and an SSE file replay step are both live
    window decodes: they carry the session, the new audio block, the VAD state
    computed on the caller thread, and everything needed to run the window
    forward and commit the result. Steps of the same decode signature that are
    queued together are gathered into one batched forward pass.
    """

    __slots__ = (
        "_final_lock",
        "block",
        "chunk_frames",
        "decode_units",
        "done",
        "enqueued",
        "error",
        "finals",
        "hard_cut",
        "left_chunks",
        "partial_text",
        "pending_finals",
        "result",
        "session",
        "signature",
        "texts",
        "vad_state",
        "window",
    )

    def __init__(
        self,
        *,
        session: Any,
        block: np.ndarray,
        vad_state: tuple[bool, float] | None,
        signature: Signature,
        left_chunks: int | None,
        chunk_frames: int,
        decode_units: Any,
    ) -> None:
        self.session = session
        self.block = block
        self.vad_state = vad_state
        self.signature = signature
        self.left_chunks = left_chunks
        self.chunk_frames = chunk_frames
        self.decode_units = decode_units
        self.window: np.ndarray | None = None
        self.hard_cut: np.ndarray | None = None
        self.texts: list[str] = []
        self.result: tuple[list[str], str] | None = None
        self.error: BaseException | None = None
        self.done = threading.Event()
        self.enqueued = time.monotonic()
        #: The partial text committed for this step, kept so a settled final can
        #: rebuild the full ``(finals, partial)`` result.
        self.partial_text = ""
        #: Finals accumulated for this step, settled one batched forward at a time.
        self.finals: list[str] = []
        #: How many of this step's finals are still decoding.
        self.pending_finals = 0
        #: Guards ``finals``/``pending_finals``: finals of one step settle from
        #: pool threads, so the count-down and the done-set must be atomic.
        self._final_lock = threading.Lock()

    def settle_final(self, text: str) -> None:
        """Record one settled final; complete the step when its last lands."""
        with self._final_lock:
            if text:
                self.finals.append(text)
            self.pending_finals -= 1
            if self.pending_finals <= 0:
                self.result = (self.finals, self.partial_text)
                self.done.set()


class _Deferred:
    """Per-piece CPU decode callables, deferred off the model thread.

    The model thread runs the GPU forward and the log-softmax, then hands the
    KenLM beam search to a worker pool. :class:`EngineCore` settles each piece
    when its callable finishes, so the next forward pass starts while the CPU
    decode is still running.
    """

    __slots__ = ("calls",)

    def __init__(self, calls: list[Callable[[], str]]) -> None:
        self.calls = calls


class BulkSubmission:
    """Handle for a bulk submission, so the caller can cancel it.

    ``result()`` blocks until the job finishes and returns one transcript per
    input piece. ``cancel()`` drops the queued pieces at the next dispatch and
    discards an in-flight piece at settle, then unblocks ``result()`` with an
    :class:`EngineBusyError`.
    """

    __slots__ = ("_core", "_job")

    def __init__(self, core: EngineCore, job: _Job) -> None:
        self._core = core
        self._job = job

    def cancel(self) -> None:
        self._core.cancel(self._job)

    def result(self) -> list[str]:
        self._job.done.wait()
        self._core._latencies.append(time.monotonic() - self._job.enqueued)
        if self._job.error is not None:
            raise self._job.error
        return [text or "" for text in self._job.texts]

    def ids(self) -> list[list[int] | None] | None:
        """Per-piece frame argmax ids, or None when words were not requested."""
        self._job.done.wait()
        return self._job.ids

    def stats(self) -> list[tuple[float, float] | None] | None:
        """Per-piece ``(avg_logprob, no_speech_prob)``, or None for bulk-less jobs."""
        self._job.done.wait()
        return self._job.stats


class EngineCore:
    """A single model-owning thread with a priority, coalescing scheduler."""

    def __init__(
        self,
        run_batch: RunBatch,
        *,
        sample_rate: int,
        window_ms: float,
        max_requests: int,
        batch_seconds: float,
        subbatch_seconds: float = 0.0,
        max_queued_pieces: int = 0,
        max_queued_interactive: int = 0,
        interactive_window_ms: float = 5.0,
        run_forward: Callable[[list[np.ndarray], bool, int | None], tuple[Any, Any]]
        | None = None,
        split_logits: Callable[[Any, Any, int, int, Any], list[str]] | None = None,
        split_logits_batch: Callable[[Any, Any, int, Any], list[list[str]]]
        | None = None,
        length_buckets: tuple[float, ...] | None = None,
        deferred_pool_workers: int = 2,
        deferred_pool_max_inflight: int = 4,
        adaptive: Any | None = None,
        circuit_threshold: int = 5,
        circuit_cooldown: float = 10.0,
        name: str = "quan-asr-server-core",
    ) -> None:
        self._run_batch = run_batch
        self._sample_rate = sample_rate
        #: Longest padded cost a single forward pass may cover, in audio
        #: seconds (``k`` pieces of up to ``n`` samples cost ``k * n``). 0 means
        #: "as large as ``batch_seconds`` allows". Lowering it caps how long the
        #: model thread can stay inside one launch, which bounds the worst-case
        #: time an interactive job can wait — the fairness/latency trade.
        self._subbatch_samples = max(0, int(subbatch_seconds * sample_rate))
        #: How long the core lingers after the first bulk piece, waiting for
        #: companions. This is the latency coalescing can add, and only to the
        #: first piece of a request. 0 means "batch only what is already queued".
        self._window_s = max(0.0, window_ms) / 1000.0
        #: How long the core lingers to gather concurrent live window steps of
        #: the same decode signature into one batched forward pass. 0 disables
        #: live batching (each step runs alone).
        self._live_window_s = max(0.0, interactive_window_ms) / 1000.0
        self._max_requests = max(1, max_requests)
        self._max_samples = max(1, int(batch_seconds * sample_rate))
        #: 0 disables the cap (unbounded queue). A positive value sheds load.
        self._max_queued_pieces = max(0, max_queued_pieces)
        self._max_queued_interactive = max(0, max_queued_interactive)
        #: Fixed length buckets in samples, for torch.compile / CUDA Graphs.
        #: ``None`` pads to the longest piece in the batch.
        self._buckets = (
            tuple(sorted(int(b * sample_rate) for b in length_buckets))
            if length_buckets
            else None
        )
        #: GPU forward for live window steps, and the logits splitters. Both are
        #: supplied by the engine so this scheduler stays model-agnostic. The
        #: batched splitter runs one argmax + one device-to-host copy over a whole
        #: live batch; the per-piece splitter is the fallback when it is absent.
        self._run_forward = run_forward
        self._split_logits = split_logits
        self._split_logits_batch = split_logits_batch
        self._name = name
        #: Worker pool for the KenLM beam search and its backpressure semaphore.
        #: The pool queue is bounded by the semaphore, so a burst cannot pile up
        #: unbounded ``(B, T, V)`` log-probs in RAM. ``None`` disables the bound.
        self._deferred_workers = max(1, deferred_pool_workers)
        self._deferred_sem: threading.Semaphore | None = (
            threading.Semaphore(max(0, deferred_pool_max_inflight))
            if deferred_pool_max_inflight > 0
            else None
        )
        self._deferred_inflight = 0
        #: EWMA controller for the gather window and subbatch budget; None keeps
        #: the static configured values.
        self._adaptive = adaptive
        #: Half-open circuit breaker over the model forward.
        self._breaker = _CircuitBreaker(circuit_threshold, circuit_cooldown)

        self._cv = threading.Condition()
        self._bulk: deque[_Piece] = deque()
        self._interactive: deque[_Job] = deque()
        #: Live window steps, split by priority: realtime (WebSocket microphone)
        #: runs before replay (SSE file replay), which runs before bulk pieces.
        self._realtime: deque[_LiveStep] = deque()
        self._replay: deque[_LiveStep] = deque()
        self._stopping = False
        self._thread: threading.Thread | None = None
        #: Worker pool for the KenLM beam search, created on first LM bulk batch.
        self._pool: Any | None = None

        # Bookkeeping, read by /metrics. Counters are plain ints (the GIL makes
        # the increments atomic enough for reporting) and the latency window is
        # a bounded deque so memory stays flat under load.
        self.batches_run = 0
        self.pieces_run = 0
        self.jobs_run = 0
        self.shed = 0
        self.model_seconds = 0.0
        self._samples_run = 0
        #: Finals collected from live commits and waiting on their batched forward.
        self._finals_pending = 0
        self._latencies: deque[float] = deque(maxlen=_LATENCY_WINDOW)
        self._batch_sizes: deque[int] = deque(maxlen=_LATENCY_WINDOW)
        #: Enqueued-to-dispatch waits, for the queue-wait percentile in /metrics.
        self._queue_waits: deque[float] = deque(maxlen=_LATENCY_WINDOW)
        #: Time-to-first-partial of a live utterance, in milliseconds: from the
        #: step that carried utterance onset to the first partial emitted.
        self._ttft: deque[float] = deque(maxlen=_LATENCY_WINDOW)
        #: Per-stage wall time of a live batch, in milliseconds. The five stages
        #: are prepare / forward / split / commit / final; each is a ring so the
        #: percentiles stay cheap and bounded. Needed to verify the P0 fixes.
        self._stage_ms: dict[str, deque[float]] = {
            name: deque(maxlen=_LATENCY_WINDOW)
            for name in ("prepare", "forward", "split", "commit", "final")
        }

    # -- lifecycle -----------------------------------------------------------

    @property
    def started(self) -> bool:
        return self._thread is not None

    def start(self) -> None:
        """Start the model thread. Idempotent."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name=self._name, daemon=True)
        self._thread.start()

    def stop(self, drain_seconds: float = 5.0) -> None:
        """Drain queued work, then stop the model thread.

        The loop keeps running until the queues are empty or ``drain_seconds``
        have passed, so a restart finishes work that is already paid for.
        Whatever is still waiting when the deadline hits fails with
        :class:`EngineBusyError`: from the caller's point of view a shutdown
        and a shed are the same — retry elsewhere.
        """
        deadline = time.monotonic() + max(0.0, drain_seconds)
        with self._cv:
            self._stopping = True
            self._cv.notify_all()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        with self._cv:
            pending = [*self._interactive]
            pending.extend({piece.job for piece in self._bulk})
            stranded = [*self._realtime, *self._replay]
            self._interactive.clear()
            self._bulk.clear()
            self._realtime.clear()
            self._replay.clear()
            self._cv.notify_all()
        for job in pending:
            job.error = EngineBusyError("the engine is shutting down")
            job.complete()
        for step in stranded:
            step.error = EngineBusyError("the engine is shutting down")
            step.done.set()
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False)
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)

    # -- submission ----------------------------------------------------------

    def submit(self, call: Callable[[], Any]) -> Any:
        """Run ``call`` on the model thread and return its result.

        This is the interactive path: it takes priority over every queued bulk
        piece and is never delayed to gather companions. ``call`` runs as one
        atomic critical section, so it may safely touch model state.
        """
        job = _Job(call=call)
        with self._cv:
            if self._stopping:
                raise EngineBusyError("the engine is shutting down")
            if (
                self._max_queued_interactive
                and len(self._interactive) >= self._max_queued_interactive
            ):
                self.shed += 1
                raise EngineBusyError(
                    "too many interactive requests in flight; retry shortly",
                    retry_after=self._retry_after(),
                )
            self._interactive.append(job)
            self._cv.notify_all()
        job.done.wait()
        self._latencies.append(time.monotonic() - job.enqueued)
        if job.error is not None:
            raise job.error
        return job.result

    def submit_bulk_job(
        self,
        wavs: list[np.ndarray],
        signature: Signature,
        context: Any = None,
    ) -> BulkSubmission:
        """Enqueue ``wavs`` and hand back a handle, without blocking.

        Raises :class:`EngineBusyError` when the queue is full rather than
        parking the caller. The caller keeps the handle so it can cancel the
        submission when its client disconnects.
        """
        if not wavs:
            return BulkSubmission(self, _Job(signature=signature, context=context))

        job = _Job(signature=signature, context=context, pieces=len(wavs))
        pieces = [_Piece(job, wav, index) for index, wav in enumerate(wavs)]
        # Copy the job's bias words onto every piece so a coalesced batch keeps
        # each piece's own prompt bias.
        bias = context[5] if isinstance(context, tuple) and len(context) > 5 else None
        for piece in pieces:
            piece.bias_words = bias

        with self._cv:
            if self._stopping:
                raise EngineBusyError("the engine is shutting down")
            if not self._breaker.allow():
                self.shed += 1
                raise EngineBusyError(
                    "engine circuit open after repeated failures",
                    retry_after=self._breaker.retry_after(),
                )
            if (
                self._max_queued_pieces
                and len(self._bulk) + len(pieces) > self._max_queued_pieces
            ):
                # The cap exists to shed *contention*, not to reject work that
                # could not fit in an empty queue: a single job larger than the
                # cap would otherwise fail forever, no matter how idle the
                # server is. Let it through on its own; the cap still applies to
                # everything queued behind it.
                if self._bulk:
                    self.shed += 1
                    raise EngineBusyError(
                        "the decode queue is full; retry once the backlog clears",
                        retry_after=self._retry_after(),
                    )
                logger.debug(
                    "admitting %d pieces past the queue cap (%d) because the "
                    "queue is empty",
                    len(pieces),
                    self._max_queued_pieces,
                )
            self._bulk.extend(pieces)
            self._cv.notify_all()
        return BulkSubmission(self, job)

    def submit_bulk(
        self,
        wavs: list[np.ndarray],
        signature: Signature,
        context: Any = None,
    ) -> list[str]:
        """Decode ``wavs``, letting the core coalesce them with other work.

        Returns one transcript per input piece, in submission order. Raises
        :class:`EngineBusyError` when the queue is full rather than parking the
        caller, and re-raises whatever the model raised otherwise.
        """
        return self.submit_bulk_job(wavs, signature, context).result()

    def submit_live(self, step: _LiveStep, priority: str = "realtime") -> Any:
        """Run one live window step and return its ``(finals, partial)``.

        Live steps take priority over every queued bulk piece. ``realtime`` is
        a WebSocket microphone step, ``replay`` an SSE file replay step; the
        former always runs first. Steps of the same decode signature that are
        queued together are batched into one forward pass by the scheduler.
        """
        with self._cv:
            if self._stopping:
                raise EngineBusyError("the engine is shutting down")
            if not self._breaker.allow():
                self.shed += 1
                raise EngineBusyError(
                    "engine circuit open after repeated failures",
                    retry_after=self._breaker.retry_after(),
                )
            queued = len(self._interactive) + len(self._realtime) + len(self._replay)
            if self._max_queued_interactive and queued >= self._max_queued_interactive:
                self.shed += 1
                raise EngineBusyError(
                    "too many interactive requests in flight; retry shortly",
                    retry_after=self._retry_after(),
                )
            queue = self._realtime if priority == "realtime" else self._replay
            queue.append(step)
            self._cv.notify_all()
        step.done.wait()
        self._latencies.append(time.monotonic() - step.enqueued)
        if step.error is not None:
            raise step.error
        return step.result

    def cancel(self, job: _Job) -> None:
        """Drop a queued job immediately; discard its in-flight piece at settle.

        Safe to call more than once and from any thread. The job's waiter is
        unblocked with an :class:`EngineBusyError` so the caller learns the
        work was dropped, not that it succeeded.
        """
        with self._cv:
            if job.done.is_set():
                return
            job.cancelled = True
            job.error = EngineBusyError("the request was cancelled")
            job.complete()
            self._cv.notify_all()

    # -- scheduler loop ------------------------------------------------------

    def _loop(self) -> None:
        while True:
            work = self._collect()
            if work is None:  # told to stop
                return
            interactive, realtime, replay, bulk = work
            try:
                self._dispatch(interactive, realtime, replay, bulk)
            except BaseException:  # pragma: no cover - defensive
                logger.exception("engine core iteration failed")

    def _collect(
        self,
    ) -> tuple[list[_Job], list[_LiveStep], list[_LiveStep], list[_Piece]] | None:
        """Block for work, then take a snapshot of what to run next.

        Interactive callables are taken immediately. Live window steps are taken
        next and, when ``interactive_window_ms`` is set, lingered over so
        concurrent steps of the same decode signature batch into one forward
        pass. If no live work arrived, the core spends its coalescing window
        waiting for bulk companions. Cancelled jobs are dropped from the
        snapshot, so a disconnected caller costs the model nothing more.
        """
        with self._cv:
            while (
                not self._interactive
                and not self._realtime
                and not self._replay
                and not self._bulk
                and not self._stopping
            ):
                self._cv.wait()
            if (
                self._stopping
                and not self._interactive
                and not self._realtime
                and not self._replay
                and not self._bulk
            ):
                return None

            interactive = [job for job in self._interactive if not job.done.is_set()]
            self._interactive.clear()
            realtime = [step for step in self._realtime if not step.done.is_set()]
            self._realtime.clear()
            replay = [step for step in self._replay if not step.done.is_set()]
            self._replay.clear()

            # Gather live companions for batching, but never delay an interactive
            # callable or bulk work that is already waiting.
            if realtime and self._live_window_s > 0:
                realtime = self._await_live(realtime, self._realtime)
            if replay and self._live_window_s > 0:
                replay = self._await_live(replay, self._replay)

            if not interactive and not realtime and not replay and self._bulk:
                self._await_companions()
                # An interactive job that arrived mid-window aborts the gather.
                # Take it now so it is dispatched ahead of the bulk snapshot.
                if self._interactive:
                    interactive = [
                        job for job in self._interactive if not job.done.is_set()
                    ]
                    self._interactive.clear()

            bulk = [piece for piece in self._bulk if not piece.job.done.is_set()]
            self._bulk.clear()
            # Record how long each unit waited in the queue before dispatch, for
            # the queue-wait percentile. This is the scheduler's own latency, not
            # the end-to-end job latency already tracked in _latencies.
            now = time.monotonic()
            for step in realtime:
                self._queue_waits.append(now - step.enqueued)
            for step in replay:
                self._queue_waits.append(now - step.enqueued)
            for piece in bulk:
                self._queue_waits.append(now - piece.job.enqueued)
            return interactive, realtime, replay, bulk

    def _await_live(
        self, steps: list[_LiveStep], queue: deque[_LiveStep]
    ) -> list[_LiveStep]:
        """Wait out the live gather window while the batch is still worth widening.

        Caller holds ``self._cv``. Returns as soon as the window closes or the
        queue holds steps from ``max_requests`` distinct callers. A new step of
        an already-gathered signature joins the batch; one of a new signature
        waits for its own batch.
        """
        deadline = time.monotonic() + self._live_window_s
        sigs = {step.signature for step in steps}
        while True:
            for step in list(queue):
                if not step.done.is_set() and step.signature in sigs:
                    queue.remove(step)
                    steps.append(step)
            if len(steps) >= self._max_requests:
                return steps
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return steps
            self._cv.wait(timeout=remaining)

    def _await_companions(self) -> None:
        """Wait out the gather window while the batch is still worth widening.

        Caller holds ``self._cv``. Returns as soon as the window closes, the
        queue holds pieces from ``max_requests`` distinct callers, or an
        interactive job arrives — interactive latency is exactly what priority
        exists to protect, so the gather never delays it.
        """
        deadline = time.monotonic() + self._effective_window_s()
        while True:
            if self._interactive or self._realtime or self._replay:
                return
            callers = {piece.job for piece in self._bulk if not piece.job.done.is_set()}
            if len(callers) >= self._max_requests:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self._cv.wait(timeout=remaining)

    def _dispatch(
        self,
        interactive: list[_Job],
        realtime: list[_LiveStep],
        replay: list[_LiveStep],
        bulk: list[_Piece],
    ) -> None:
        for job in interactive:
            self._run_interactive(job)

        # realtime (WebSocket) before replay (SSE) before bulk, so a file replay
        # never queues level with a live microphone.
        self._run_live_queue(realtime)
        self._run_live_queue(replay)

        if not bulk:
            return

        groups: dict[Signature, list[_Piece]] = {}
        for piece in bulk:
            groups.setdefault(piece.job.signature, []).append(piece)

        subs: list[list[_Piece]] = []
        for pieces in groups.values():
            subs.extend(self._pack(pieces))

        for index, sub in enumerate(subs):
            # Preempt between sub-batches, but always run the first one so
            # gathered work keeps making progress no matter how busy the
            # interactive stream is.
            if index and self._has_interactive():
                self._requeue([piece for rest in subs[index:] for piece in rest])
                return
            self._run_bulk(sub)

    def _run_live_queue(self, steps: list[_LiveStep]) -> None:
        """Batch live steps by decode signature and run each batch."""
        if not steps:
            return
        groups: dict[Signature, list[_LiveStep]] = {}
        for step in steps:
            groups.setdefault(step.signature, []).append(step)
        for group in groups.values():
            self._run_live_group(group)

    def _record_stage(self, name: str, started: float) -> None:
        """Append one stage's wall time (ms) to its ring for percentile reporting."""
        self._stage_ms[name].append((time.monotonic() - started) * 1000.0)

    def _run_live_group(self, steps: list[_LiveStep]) -> None:
        """One batched window forward over live steps of the same signature.

        ``prepare`` (buffer + hard cut) runs per session with no model call, the
        windows go through one forward pass, one batched argmax splits the logits
        back per session, and every session commits its partial. Finals are
        collected and run as one batched full-context forward per signature after
        all partials commit, so a 30 s hard cut never stalls the rest of the live
        batch. Each stage is timed into ``_stage_ms`` for the P0 observability
        budget.
        """
        started = time.monotonic()
        for step in steps:
            try:
                step.window, step.hard_cut = step.session.prepare(
                    step.block, step.vad_state
                )
            except BaseException as exc:  # pragma: no cover - defensive
                step.error = exc
                step.done.set()
        self._record_stage("prepare", started)

        decode_steps = [step for step in steps if step.window is not None]
        if decode_steps and self._run_forward is not None:
            wavs = [
                (
                    step.session.forward_window(step.window)
                    if hasattr(step.session, "forward_window")
                    else step.window
                )
                for step in decode_steps
            ]
            started = time.monotonic()
            try:
                logits, lens = self._run_forward(
                    wavs, True, decode_steps[0].left_chunks
                )
            except BaseException as exc:
                for step in decode_steps:
                    step.error = exc
                    step.done.set()
                return
            finally:
                self._record_stage("forward", started)
            started = time.monotonic()
            self._split_live_logits(logits, lens, decode_steps)
            self._record_stage("split", started)

        # Commit every partial before any final forward runs. Finals are collected
        # and batched across sessions, so the live batch returns in one window
        # forward's time and the finals in one final forward's time.
        started = time.monotonic()
        pending: list[tuple[_LiveStep, np.ndarray, str]] = []
        for step in steps:
            if step.error is not None:
                continue
            try:
                finals_pending, partial = step.session.commit(
                    step.window, step.texts, step.hard_cut
                )
                step.partial_text = partial
                step.result = ([], partial)
                # Time-to-first-partial: the step that carried utterance onset
                # (the session's first non-empty partial) times from enqueue.
                if partial and getattr(step.session, "_onset", False):
                    self._ttft.append((time.monotonic() - step.enqueued) * 1000.0)
                if not finals_pending:
                    step.done.set()
                else:
                    step.pending_finals = len(finals_pending)
                    self._finals_pending += len(finals_pending)
                    for wav, kind in finals_pending:
                        pending.append((step, wav, kind))
            except BaseException as exc:
                step.error = exc
                step.done.set()
        self._record_stage("commit", started)
        if pending:
            started = time.monotonic()
            self._run_finals(pending)
            self._record_stage("final", started)

    def _split_live_logits(
        self, logits: Any, lens: Any, decode_steps: list[_LiveStep]
    ) -> None:
        """Split a batched window forward's logits back per live step.

        Prefers the batched splitter (one argmax + one device-to-host copy over
        the whole batch) and falls back to the per-piece splitter when the engine
        did not supply one.
        """
        if self._split_logits_batch is not None:
            try:
                texts = self._split_logits_batch(
                    logits,
                    lens,
                    decode_steps[0].chunk_frames,
                    decode_steps[0].decode_units,
                )
            except BaseException as exc:  # pragma: no cover - defensive
                for step in decode_steps:
                    step.error = exc
                    step.done.set()
                return
            for step, step_texts in zip(decode_steps, texts, strict=True):
                step.texts = step_texts
            return
        for index, step in enumerate(decode_steps):
            try:
                step.texts = self._split_logits(
                    logits, lens, index, step.chunk_frames, step.decode_units
                )
            except BaseException as exc:  # pragma: no cover - defensive
                step.error = exc
                step.done.set()

    def _run_finals(self, pending: list[tuple[_LiveStep, np.ndarray, str]]) -> None:
        """Batch the pending finals of a live group into one forward per signature.

        All finals of one decode signature share ``(streaming=False, left=None)``
        and the same decoder, so they go through a single full-context forward
        instead of one per session. Greedy finals settle immediately; beam-search
        finals are handed to the bounded worker pool like bulk pieces.
        """
        groups: dict[Signature, list[tuple[_LiveStep, np.ndarray, str]]] = {}
        for step, wav, kind in pending:
            session = step.session
            key = (id(session.decoder), session.beam_width)
            groups.setdefault(key, []).append((step, wav, kind))

        for group in groups.values():
            wavs: list[np.ndarray] = []
            owners: list[tuple[_LiveStep, np.ndarray]] = []
            for step, wav, _kind in group:
                padded = step.session.prepare_final(wav)
                if padded.size == 0:
                    step.settle_final("")
                    self._finals_pending -= 1
                    continue
                wavs.append(padded)
                owners.append((step, wav))
            if not wavs:
                continue
            decoder = group[0][0].session.decoder
            beam_width = group[0][0].session.beam_width
            try:
                result = self._run_batch(wavs, (False, None, decoder, beam_width))
            except BaseException as exc:
                for step, _wav in owners:
                    step.error = exc
                    step.done.set()
                    self._finals_pending -= 1
                continue
            if isinstance(result, _Deferred):
                self._launch_deferred_finals(owners, result)
            else:
                for (step, _wav), text in zip(owners, result, strict=True):
                    step.settle_final(text or "")
                    self._finals_pending -= 1

    def _has_interactive(self) -> bool:
        with self._cv:
            return bool(self._interactive or self._realtime or self._replay)

    def _requeue(self, pieces: list[_Piece]) -> None:
        """Push pieces back to the head of the queue, preserving their order."""
        if not pieces:
            return
        with self._cv:
            for piece in reversed(pieces):
                self._bulk.appendleft(piece)
            self._cv.notify_all()

    # -- execution -----------------------------------------------------------

    def _run_interactive(self, job: _Job) -> None:
        started = time.monotonic()
        try:
            job.result = job.call()
            self.jobs_run += 1
        except BaseException as exc:
            job.error = exc
        finally:
            self.model_seconds += time.monotonic() - started
            job.complete()

    def _run_bulk(self, sub: list[_Piece]) -> None:
        wavs = [piece.wav for piece in sub]
        # The engine's bulk context is a 5-tuple whose fifth element is the
        # word-timestamp flag. When set, hand _run_batch a fresh sink list it
        # fills with each piece's frame argmax ids, then attach them to the
        # pieces before settling. Any other context (a string, None, a 4-tuple)
        # passes through untouched, so fake run_batch doubles keep working.
        base = sub[0].job.context
        is_tuple5 = isinstance(base, tuple) and len(base) >= 5
        word_ts = is_tuple5 and base[4] is True
        # Per-piece bias words ride on each piece (set at submit time from the
        # job's context), so pieces from different prompts that coalesce into
        # one GPU batch still decode with their own bias set.
        bias_list = [getattr(piece, "bias_words", None) for piece in sub]
        # Confidence metadata sink, aligned with ``sub``. The engine's batch
        # runner fills one (avg_logprob, no_speech_prob) per piece; we attach
        # them to the pieces before settling so the job can report them.
        stats_sink: list[tuple[float, float] | None] = []
        if is_tuple5:
            # Replace the flag with the sink _run_batch fills (a list when words
            # were asked for, None otherwise), and append the bias list and the
            # stats sink.
            sink: list[list[int]] | None = [] if word_ts else None
            context: Any = (*base[:4], sink, bias_list, stats_sink)
        else:
            sink = None
            context = base
        started = time.monotonic()
        try:
            result = self._run_batch(wavs, context)
            if not isinstance(result, _Deferred) and len(result) != len(sub):
                raise RuntimeError(
                    f"expected {len(sub)} transcripts, got {len(result)}"
                )
            if sink is not None and len(sink) == len(sub):
                for piece, ids in zip(sub, sink, strict=True):
                    piece.ids = ids
            if is_tuple5 and len(stats_sink) == len(sub):
                for piece, stats in zip(sub, stats_sink, strict=True):
                    piece.stats = stats
        except BaseException as exc:
            # A model forward failure (CUDA OOM, transient runtime error) feeds
            # the circuit breaker; load shedding and client errors do not.
            if not isinstance(exc, EngineBusyError):
                self._breaker.record_failure()
                self._recover_cuda()
            # Fail every job that owned a piece in this sub-batch. A job may
            # straddle sub-batches, but once it has an error the caller has
            # already been unblocked, so later pieces simply complete quietly.
            for job in {piece.job for piece in sub}:
                job.error = exc
                job.complete()
            for piece in sub:
                self._settle(piece, "")
            return
        finally:
            self.model_seconds += time.monotonic() - started

        self._breaker.record_success()
        self.batches_run += 1
        self.pieces_run += len(sub)
        self._samples_run += sum(len(wav) for wav in wavs)
        self._batch_sizes.append(len(sub))
        if self._adaptive is not None:
            from .adaptive import BatchObservation

            self._adaptive.observe(
                BatchObservation(
                    queue_wait_s=max(0.0, started - sub[0].job.enqueued),
                    batch_latency_s=time.monotonic() - started,
                    audio_seconds=sum(len(wav) for wav in wavs) / self._sample_rate,
                    queued_pieces=len(self._bulk),
                    active_live_steps=len(self._realtime) + len(self._replay),
                )
            )

        if isinstance(result, _Deferred):
            # The GPU forward is done; the KenLM beam search runs on the worker
            # pool so the next forward pass can start now.
            self._deferred_settle(sub, result)
            return
        for piece, text in zip(sub, result, strict=True):
            self._settle(piece, text or "")

    def _deferred_settle(self, sub: list[_Piece], deferred: _Deferred) -> None:
        # Acquire on the model thread before launching: when the bound is reached
        # the model thread waits here instead of piling more log-probs into RAM.
        if self._deferred_sem is not None:
            self._deferred_sem.acquire()
        self._deferred_inflight += 1
        state = {"remaining": len(sub)}
        lock = threading.Lock()
        pool = self._cpu_pool()
        for piece, call in zip(sub, deferred.calls, strict=True):
            pool.submit(self._settle_deferred, piece, call, state, lock)

    def _settle_deferred(
        self,
        piece: _Piece,
        call: Callable[[], str],
        state: dict[str, int],
        lock: threading.Lock,
    ) -> None:
        try:
            text = call()
        except BaseException as exc:
            piece.job.error = exc
            piece.job.complete()
            self._settle(piece, "")
        else:
            self._settle(piece, text or "")
        finally:
            self._release_deferred(state, lock)

    def _launch_deferred_finals(
        self, owners: list[tuple[_LiveStep, np.ndarray]], deferred: _Deferred
    ) -> None:
        if self._deferred_sem is not None:
            self._deferred_sem.acquire()
        self._deferred_inflight += 1
        state = {"remaining": len(owners)}
        lock = threading.Lock()
        pool = self._cpu_pool()
        for (step, _wav), call in zip(owners, deferred.calls, strict=True):
            pool.submit(self._settle_final_deferred, step, call, state, lock)

    def _settle_final_deferred(
        self,
        step: _LiveStep,
        call: Callable[[], str],
        state: dict[str, int],
        lock: threading.Lock,
    ) -> None:
        try:
            text = call()
        except BaseException as exc:
            step.error = exc
            step.done.set()
        else:
            step.settle_final(text or "")
        finally:
            self._finals_pending -= 1
            self._release_deferred(state, lock)

    def _release_deferred(self, state: dict[str, int], lock: threading.Lock) -> None:
        """Count one deferred piece down; free the batch's semaphore slot at zero."""
        with lock:
            state["remaining"] -= 1
            last = state["remaining"] == 0
        if last:
            self._deferred_inflight -= 1
            if self._deferred_sem is not None:
                self._deferred_sem.release()

    def _cpu_pool(self) -> Any:
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(
                max_workers=self._deferred_workers, thread_name_prefix="quan-asr-lm"
            )
        return self._pool

    def _settle(self, piece: _Piece, text: str) -> None:
        """Record one piece's transcript and complete its job if it was last."""
        job = piece.job
        piece.text = text
        if job.done.is_set():
            # The job already failed or was cancelled; nothing left to fill in.
            return
        if job.texts[piece.ordinal] is None:
            job.remaining -= 1
        job.texts[piece.ordinal] = text
        if job.ids is not None:
            job.ids[piece.ordinal] = piece.ids
        if job.stats is not None:
            job.stats[piece.ordinal] = piece.stats
        if job.remaining <= 0:
            job.result = job.texts
            self.jobs_run += 1
            job.complete()

    def _pack(self, pieces: list[_Piece]) -> list[list[_Piece]]:
        """Greedily pack pieces by padded cost, like the library's own batching.

        A forward pass pads every piece to the longest in the batch, so a batch
        of *k* pieces of at most *n* samples costs ``k * n``. Sorting ascending
        and admitting a piece while that product still fits the budget keeps
        short pieces from being dragged up to a long piece's length.

        The effective budget is the smaller of ``batch_seconds`` and
        ``subbatch_seconds``: the latter exists purely so a large file becomes
        several launches the scheduler can preempt between, instead of one
        uninterruptible pass that blocks live audio for its whole duration.
        """
        budget = self._max_samples
        subbatch = self._effective_subbatch_samples()
        if subbatch:
            budget = min(budget, subbatch)

        if self._buckets:
            # Fixed length buckets: pad each piece up to its bucket so the
            # forward shape is stable for torch.compile / CUDA Graphs. The
            # reported timestamps keep the original span; only the decoded
            # audio is padded.
            def cost(piece: _Piece) -> int:
                n = len(piece.wav)
                for bucket in self._buckets:
                    if n <= bucket:
                        if n < bucket:
                            piece.wav = np.pad(
                                piece.wav, (0, bucket - n), constant_values=0
                            )
                        return bucket
                return n

            ordered = sorted(pieces, key=cost)
            batches: list[list[_Piece]] = []
            current: list[_Piece] = []
            for piece in ordered:
                padded = cost(piece) * (len(current) + 1)
                if current and padded > budget:
                    batches.append(current)
                    current = [piece]
                else:
                    current.append(piece)
            if current:
                batches.append(current)
            return batches

        ordered = sorted(pieces, key=lambda piece: len(piece.wav))
        batches = []
        current = []

        for piece in ordered:
            padded = len(piece.wav) * (len(current) + 1)
            if current and padded > budget:
                batches.append(current)
                current = [piece]
            else:
                current.append(piece)

        if current:
            batches.append(current)
        return batches

    # -- introspection -------------------------------------------------------

    @property
    def queued_pieces(self) -> int:
        return len(self._bulk)

    @property
    def queued_interactive(self) -> int:
        return len(self._interactive)

    def _recover_cuda(self) -> None:
        """Safe CUDA cache recovery after a forward failure, on the model thread.

        Guarded so a CPU-only or torch-less environment never raises here: the
        recovery is best-effort and must not mask the original failure.
        """
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # pragma: no cover - defensive
            logger.debug("cuda empty_cache recovery skipped", exc_info=True)

    def _effective_window_s(self) -> float:
        """The gather window the controller currently allows, in seconds."""
        if self._adaptive is not None:
            return self._adaptive.effective_window_ms / 1000.0
        return self._window_s

    def _effective_subbatch_samples(self) -> int:
        """The fair-share preemption budget the controller currently allows."""
        if self._adaptive is not None:
            return self._adaptive.effective_subbatch_samples
        return self._subbatch_samples

    def _retry_after(self) -> int:
        """How long a shed caller should wait, from the backlog and drain rate.

        ``Retry-After`` is the queued audio in seconds divided by the recent
        drain rate (samples decoded per second of model time), clamped to
        1..30 s. Without history the answer is the floor, 1 s.
        """
        queued_samples = sum(len(piece.wav) for piece in self._bulk)
        if queued_samples <= 0 or self.model_seconds <= 0 or self._samples_run <= 0:
            return 1
        drain_rate = self._samples_run / self.model_seconds
        if drain_rate <= 0:
            return 1
        return max(1, min(30, math.ceil(queued_samples / drain_rate)))

    def stats(self) -> dict[str, Any]:
        """A metrics-ready snapshot. Cheap enough to call on every scrape."""
        return {
            "batches_run": self.batches_run,
            "pieces_run": self.pieces_run,
            "jobs_run": self.jobs_run,
            "queued_pieces": len(self._bulk),
            "queued_interactive": len(self._interactive),
            "queued_realtime": len(self._realtime),
            "queued_replay": len(self._replay),
            "shed": self.shed,
            "avg_batch_size": (
                round(sum(self._batch_sizes) / len(self._batch_sizes), 3)
                if self._batch_sizes
                else None
            ),
            "p95_latency_ms": self._percentile(0.95),
            "p50_latency_ms": self._percentile(0.50),
            "queue_wait_p95_ms": self._percentile_of(self._queue_waits, 0.95),
            "ttft_p50_ms": self._percentile_of(self._ttft, 0.50),
            "ttft_p95_ms": self._percentile_of(self._ttft, 0.95),
            "finals_pending": self._finals_pending,
            "deferred_inflight": self._deferred_inflight,
            "batch_size_p50": self._percentile_of(self._batch_sizes, 0.50, scale=1.0),
            "batch_size_p95": self._percentile_of(self._batch_sizes, 0.95, scale=1.0),
            "rtfx": self._rtfx(),
            "stage_p50_ms": {
                name: self._percentile_of(ring, 0.50)
                for name, ring in self._stage_ms.items()
            },
            "stage_p95_ms": {
                name: self._percentile_of(ring, 0.95)
                for name, ring in self._stage_ms.items()
            },
            "model_seconds": round(self.model_seconds, 3),
            "circuit_open": self._breaker.open,
            "consecutive_failures": self._breaker.consecutive_failures,
            "adaptive": (
                self._adaptive.snapshot() if self._adaptive is not None else None
            ),
        }

    def _percentile(self, quantile: float) -> float | None:
        return self._percentile_of(self._latencies, quantile)

    def _rtfx(self) -> float | None:
        """Real-time factor x: audio seconds decoded per wall second of model.

        Cumulative over the process lifetime: total samples run over the sample
        rate, divided by total model-thread seconds. None until a batch has run.
        """
        if self.model_seconds <= 0 or self._samples_run <= 0:
            return None
        return round(self._samples_run / self._sample_rate / self.model_seconds, 3)

    def _percentile_of(
        self, sample_deque: deque[float], quantile: float, scale: float = 1000.0
    ) -> float | None:
        # ``sorted`` on a deque being appended to by another thread can raise,
        # so take a snapshot first. It also keeps the sort off the hot path that
        # records latencies. ``scale`` is 1000 for millisecond latencies and 1
        # for counts such as batch size.
        sample = list(sample_deque)
        if not sample:
            return None
        ordered = sorted(sample)
        index = min(len(ordered) - 1, int(quantile * len(ordered)))
        return round(ordered[index] * scale, 3)
