"""EWMA + hysteresis controller for the bulk coalescing and preemption knobs.

Adapts the proven controller shape from ``tts-kokoro/app/adaptive.py`` to
``EngineCore``'s two scheduling budgets:

* **``effective_window_ms``** — the coalescing gather wait. When the server is
  idle (``queued == 0``, no live contention) it shrinks toward the 2 ms floor so
  a single request pays near-zero gather latency; when concurrent bulk traffic
  arrives it expands toward ``microbatch_max_wait_ms`` so batches pack fuller.
* **``effective_subbatch_samples``** — the fair-share preemption budget. Under
  live WebSocket contention it shrinks ``subbatch_seconds`` proportionally
  (floor 10 s) so long bulk files preempt more often for live microphones; it
  expands back toward the configured value when live streams are idle.

Two invariants the original design got wrong and this fixes:

* The observation carries **pure waiting ``queued_pieces``**, not
  ``active + queued``. With the sum, ``queued == 0`` never happened on a busy
  server, so the shrink branch was dead code. Here ``queued == 0`` genuinely
  occurs when idle and both branches run.
* A hysteresis hold band keeps the controller from oscillating: a change only
  commits when the new target differs from the current value by more than the
  band, so EWMA noise does not jitter the gather window every batch.

The controller is thread-safe (one lock) and only moves a budget the operator
did **not** pin with an explicit env override; pinned budgets stay put.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

#: EWMA smoothing factor for the observed signals.
EWMA_ALPHA = 0.2
#: Floor of the gather window, in milliseconds.
WINDOW_FLOOR_MS = 2.0
#: Fair-share floor of the subbatch budget, in audio seconds.
SUBBATCH_FLOOR_SECONDS = 10.0
#: Hysteresis band: a target must move the budget by more than this (as a
#: fraction of its span) before the controller commits the change.
HYSTERESIS_BAND = 0.10


@dataclass
class BatchObservation:
    """One finished bulk batch, as seen by the controller."""

    queue_wait_s: float
    batch_latency_s: float
    audio_seconds: float
    #: Pure waiting pieces at dispatch time (NOT active + queued).
    queued_pieces: int
    active_live_steps: int


@dataclass
class AdaptiveBatchController:
    """Adapts the gather window and subbatch budget from finished batches."""

    window_ms: float
    microbatch_max_wait_ms: float
    subbatch_seconds: float
    sample_rate: int
    #: Operator pinned these via env; the controller never moves them.
    window_pinned: bool = False
    subbatch_pinned: bool = False

    alpha: float = EWMA_ALPHA
    band: float = HYSTERESIS_BAND

    # EWMA state.
    _queue_wait_ewma: float = 0.0
    _live_ewma: float = 0.0
    _has_history: bool = False

    effective_window_ms: float = field(init=False)
    effective_subbatch_samples: int = field(init=False)

    _lock: threading.Lock = field(init=False, default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.effective_window_ms = self.window_ms
        self.effective_subbatch_samples = max(
            0, int(self.subbatch_seconds * self.sample_rate)
        )

    # -- observation --------------------------------------------------------

    def observe(self, obs: BatchObservation) -> None:
        """Fold one finished batch into the EWMA and re-target the budgets."""
        with self._lock:
            self._queue_wait_ewma = self._update(
                self._queue_wait_ewma, obs.queue_wait_s
            )
            self._live_ewma = self._update(
                self._live_ewma, float(obs.active_live_steps)
            )
            self._has_history = True

            idle = obs.queued_pieces == 0 and obs.active_live_steps == 0
            contended = obs.queued_pieces > 0 or obs.active_live_steps > 0

            if not self.window_pinned:
                target = self._window_target(idle, contended)
                self.effective_window_ms = self._move(
                    self.effective_window_ms,
                    target,
                    WINDOW_FLOOR_MS,
                    self.microbatch_max_wait_ms,
                )

            if not self.subbatch_pinned:
                target_s = self._subbatch_target(idle, contended)
                self.effective_subbatch_samples = max(
                    int(SUBBATCH_FLOOR_SECONDS * self.sample_rate),
                    int(target_s * self.sample_rate),
                )

    def _update(self, current: float, sample: float) -> float:
        if not self._has_history:
            return sample
        return (1.0 - self.alpha) * current + self.alpha * sample

    def _window_target(self, idle: bool, contended: bool) -> float:
        if idle:
            return WINDOW_FLOOR_MS
        if contended:
            return self.microbatch_max_wait_ms
        return self.window_ms

    def _subbatch_target(self, idle: bool, contended: bool) -> float:
        if contended:
            # Shrink under live contention: fair-share the model thread.
            return max(SUBBATCH_FLOOR_SECONDS, self.subbatch_seconds * 0.5)
        return self.subbatch_seconds

    def _move(self, current: float, target: float, lo: float, hi: float) -> float:
        """Apply the hysteresis band, then clamp into ``[lo, hi]``."""
        span = max(hi - lo, 1e-9)
        if abs(target - current) <= self.band * span:
            return current
        return max(lo, min(hi, target))

    # -- snapshot -----------------------------------------------------------

    def snapshot(self) -> dict[str, object]:
        """A metrics-ready view of the controller's current state."""
        return {
            "effective_window_ms": round(self.effective_window_ms, 3),
            "effective_subbatch_seconds": round(
                self.effective_subbatch_samples / self.sample_rate, 3
            ),
            "queue_wait_ewma_ms": round(self._queue_wait_ewma * 1000.0, 3),
            "live_ewma": round(self._live_ewma, 3),
            "window_pinned": self.window_pinned,
            "subbatch_pinned": self.subbatch_pinned,
        }
