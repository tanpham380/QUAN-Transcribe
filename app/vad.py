"""Voice activity detection, used to stop decoding silence and ringback.

Why this exists: real call/voicemail audio is mostly *not* speech. A measured
90 s voicemail greeting had 78 s of digital silence and ringback tone and only
7 s of speech; a 72 s sales call had 59% speech. The CTC model correctly returns
nothing for the silent parts, but it still pays for them: a forward pass over
83 s of silence costs the same as 83 s of speech. Detecting speech first lets us
decode far less audio and cut pieces on real pauses instead of on the quietest
50 ms window.

Two interfaces, one contract:

* :class:`VAD` — whole-file detection for the bulk path. ``regions()`` returns
  the speech ranges to decode. Silero v6 with dual-threshold hysteresis when
  the ``vad`` extra is installed; an energy detector otherwise, so a missing
  package degrades instead of failing the request.
* :class:`StreamVAD` — frame-by-frame detection for the live session. It
  latches ``has_speech`` and tracks the silence tail, which is what lets the
  live buffer trim only while nothing has been spoken yet.

Three things make this safe to add to a serving path:

* **Lazy and optional.** ``silero_vad`` (and its ``onnxruntime`` backend) are
  imported on first use, so the process still starts instantly and the package
  is not required at all when the VAD is off.
* **No torch side effects.** ``silero_vad.model`` calls
  ``torch.set_num_threads(1)`` at import time. Left alone that would silently
  cripple CPU decoding for the whole process, so the thread count is captured
  before the import and restored afterwards.
* **Short clips bypass.** A clip shorter than ``short_bypass_s`` has too little
  audio for a reliable decision, so it is decoded whole.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

#: Silero only supports 8 kHz and 16 kHz, and the engine works at 16 kHz.
VAD_SAMPLE_RATE = 16000
#: Silero consumes fixed windows: 512 samples (32 ms) at 16 kHz.
VAD_WINDOW_SAMPLES = 512
#: Energy fallback: frames are this long too, so both detectors agree on cut
#: points and the two backends are interchangeable in tests.
ENERGY_WINDOW_SAMPLES = 512
#: TEN VAD consumes fixed 16 ms frames: 256 samples at 16 kHz. A 512-sample VAD
#: window is two TEN frames.
TEN_FRAME_SAMPLES = 256


@dataclass(frozen=True, slots=True)
class VadConfig:
    """Tuning for :class:`VAD` and :class:`StreamVAD`."""

    enabled: bool = False
    #: Speech probability above which a 32 ms window counts as speech.
    threshold: float = 0.5
    #: Hysteresis floor for :class:`StreamVAD`: once speech has latched, a
    #: frame must fall below ``threshold * negative_ratio`` to count as
    #: silence. Prevents flicker on noisy telephony and ringback.
    negative_ratio: float = 0.35
    #: Shortest run of speech worth keeping, and the silence that ends it (ms).
    #: 120 ms keeps a single short Vietnamese syllable ("vâng", "có") instead of
    #: swallowing it as noise; the rebuild spec sets the same floor.
    min_speech_ms: int = 120
    min_silence_ms: int = 300
    #: Padding added around every speech region, in milliseconds. Silero
    #: defaults to 30 ms, which is too tight for this encoder: the first
    #: syllable of a region gets clipped ("quý khách" -> "cách"). 250 ms keeps
    #: it while still discarding long silences.
    speech_pad_ms: int = 250
    #: When true, silence-only pieces are dropped instead of decoded. The model
    #: returns "" for them, so this is a pure compute saving, not a quality
    #: trade-off.
    trim_silence: bool = True
    #: Clips shorter than this many seconds skip VAD entirely.
    short_bypass_s: float = 4.0
    #: Size of the pooled Silero session pool. ``None`` falls back to a floor of
    #: four. Live streams borrow one dedicated session each; when the pool is
    #: exhausted a new stream degrades to the energy detector instead of sharing
    #: carried state.
    pool_size: int | None = None
    #: Which backend produces the speech probabilities: ``silero`` (default),
    #: ``ten`` (TEN VAD), or ``energy``. An unknown value falls back to Silero.
    backend: str = "silero"


class VadPoolExhausted(RuntimeError):
    """The Silero session pool has no free session for a new live stream.

    Raised instead of handing out the shared model, so two streams never
    interleave frames through one carried state. :class:`StreamVAD` catches it
    and falls back to the energy detector.
    """


class _SessionPoolBackend:
    """Lazy-load plus a pool of dedicated stateful sessions.

    Both Silero and TEN VAD keep carried state between calls, so a whole-file
    detection and every live stream need their own session. This base owns the
    lazy shared model, the session pool, and the borrow/return protocol; the
    subclasses supply loading (``_load_fresh``), scoring (``_score``), and the
    whole-file windowing (``probabilities``).
    """

    #: Human-readable backend name, used in log and error messages.
    name = "vad"

    def __init__(self, config: VadConfig) -> None:
        self.config = config
        self._model: Any | None = None
        self._load_error: str | None = None
        self._load_lock = threading.Lock()
        self._lock = threading.Lock()
        self.backend: str | None = None
        #: A small pool of dedicated sessions for live streams, so concurrent
        #: WebSocket connections each carry their own state without loading a
        #: new model per connection.
        self._pool: deque[Any] = deque()
        self._pool_lock = threading.Lock()
        self._created = 0
        # Honour the configured pool size; auto_tune already floors it at 4 in
        # production, so this only needs a fallback for an unset value.
        self._pool_size = config.pool_size or 4

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> Any:
        """Load the shared model on first use and return it."""
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is None:
                self._model = self._load()
        return self._model

    def _load_fresh(self) -> Any:
        """Load one fresh model with its own carried state. Raises if absent."""
        raise NotImplementedError

    def _reset(self, session: Any) -> None:
        """Clear a session's carried state before it returns to the pool."""
        with contextlib.suppress(Exception):  # session without a reset method
            session.reset_states()

    def acquire_session(self, *, share_fallback: bool = True) -> Any:
        """Borrow a stateful session for one live stream or offline call.

        The shared model from :meth:`load` serves whole-file detection. Live
        streams need their own carried state, so they borrow a dedicated session
        from a pool instead of loading a new model per WebSocket connection.

        ``share_fallback`` decides what happens when the pool is exhausted:
        whole-file detection passes ``True`` and gets the shared model as a last
        resort (the caller locks it), while a live stream passes ``False`` and
        gets :class:`VadPoolExhausted` so it can degrade to the energy detector
        instead of interleaving frames through a session another stream owns.
        """
        self.load()
        with self._pool_lock:
            if self._pool:
                return self._pool.popleft()
            grow = self._created < self._pool_size
            if grow:
                self._created += 1
        if grow:
            try:
                return self._load_fresh()
            except Exception:  # pragma: no cover - depends on the install
                logger.warning(
                    "stream vad: could not create a session, sharing the model",
                    exc_info=True,
                )
        if not share_fallback:
            raise VadPoolExhausted(
                f"the {self.name} session pool is full ({self._pool_size} sessions)"
            )
        return self._model

    def release_session(self, session: Any) -> None:
        """Return a borrowed session to the pool, resetting its carried state."""
        if session is None or session is self._model:
            return
        self._reset(session)
        with self._pool_lock:
            if len(self._pool) < self._pool_size:
                self._pool.append(session)


class _SileroBackend(_SessionPoolBackend):
    """Silero v6 speech probabilities, lazily loaded and pool-serialised."""

    name = "silero"

    def _load_fresh(self) -> Any:
        """Load one fresh Silero model (ONNX preferred). Raises if absent.

        Each call returns a new model object with its own carried state, so a
        live stream can hold one without disturbing the shared whole-file model.
        """
        import torch

        # ``silero_vad.model`` calls ``torch.set_num_threads(1)`` at import
        # time, which would cap CPU decoding for the whole process. Capture
        # and restore it around the import.
        threads = torch.get_num_threads()
        from silero_vad import load_silero_vad

        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)
            logger.debug(
                "restored torch threads to %d after importing silero_vad",
                threads,
            )

        # The ONNX session is ~2.5x faster than the TorchScript build on
        # CPU and needs no GPU, so prefer it and fall back when the
        # onnxruntime wheel is not installed.
        try:
            model = load_silero_vad(onnx=True)
            self.backend = "onnx"
        except Exception:  # pragma: no cover - depends on the install
            logger.debug("onnx backend unavailable, using torchscript", exc_info=True)
            model = load_silero_vad(onnx=False)
            self.backend = "jit"
        return model

    def _load(self) -> Any:
        started = time.perf_counter()
        try:
            model = self._load_fresh()
        except ImportError as exc:
            self._load_error = (
                "silero-vad is not installed; install the 'vad' extra "
                "(pip install '.[vad]') or set USE_VAD=false"
            )
            logger.warning("%s", self._load_error)
            raise RuntimeError(self._load_error) from exc

        logger.info(
            "silero vad ready (%s) in %.2fs",
            self.backend,
            time.perf_counter() - started,
        )
        return model

    def _score(self, session: Any, window: np.ndarray) -> float:
        """Score one 512-sample window with a dedicated Silero session."""
        import torch

        audio = torch.from_numpy(np.ascontiguousarray(window, dtype=np.float32))
        # The session is dedicated to this stream, so no global lock: two
        # streams scoring their own sessions never contend.
        return float(session(audio, VAD_SAMPLE_RATE).item())

    def probabilities(self, wav: np.ndarray) -> np.ndarray:
        """Per-window speech probabilities, one per 512-sample window.

        Silero keeps state between calls, so each call borrows a dedicated
        pooled session, resets it, runs the whole file, and returns it. That
        keeps concurrent uploads off one global lock: two 90 s files decode in
        parallel instead of queueing behind each other. Only the exhausted-pool
        last resort (the shared model) takes the lock.
        """
        import torch

        audio = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
        session = self.acquire_session()
        if session is self._model:
            # Last resort: the shared model, serialised by the global lock.
            with self._lock:
                return self._run_windows(session, audio)
        try:
            return self._run_windows(session, audio)
        finally:
            self.release_session(session)

    def _run_windows(self, model: Any, audio: Any) -> np.ndarray:
        """Reset ``model`` and score ``audio`` in fixed 512-sample windows."""
        import torch

        model.reset_states()
        probs: list[float] = []
        for start in range(0, len(audio), VAD_WINDOW_SAMPLES):
            window = audio[start : start + VAD_WINDOW_SAMPLES]
            if window.numel() < VAD_WINDOW_SAMPLES:
                window = torch.nn.functional.pad(
                    window, (0, VAD_WINDOW_SAMPLES - window.numel())
                )
            probs.append(float(model(window, VAD_SAMPLE_RATE).item()))
        return np.asarray(probs, dtype=np.float64)


class _TenVadBackend(_SessionPoolBackend):
    """TEN VAD speech probabilities: ~1 ms/frame, stronger on noisy telephony.

    TEN consumes fixed 16 ms frames (256 samples at 16 kHz). A 512-sample VAD
    window is two TEN frames; the window probability is the larger of the two,
    so a speech onset anywhere in the window is not missed. The package is
    imported lazily and a missing install degrades to the energy detector.
    """

    name = "ten"

    def _load_fresh(self) -> Any:
        """Load one fresh TEN VAD session. Raises if the package is absent."""
        from ten_vad import TenVad

        model = TenVad()
        self.backend = "ten"
        return model

    def _load(self) -> Any:
        started = time.perf_counter()
        try:
            model = self._load_fresh()
        except ImportError as exc:
            self._load_error = (
                "ten-vad is not installed; install the 'vad' extra "
                "(pip install '.[vad]') or set VAD_BACKEND=silero"
            )
            logger.warning("%s", self._load_error)
            raise RuntimeError(self._load_error) from exc

        logger.info("ten vad ready in %.2fs", time.perf_counter() - started)
        return model

    def _reset(self, session: Any) -> None:
        with contextlib.suppress(Exception):  # session without a reset method
            session.reset()

    def _score(self, session: Any, window: np.ndarray) -> float:
        """Score one 512-sample window as two 16 ms TEN frames, taking the max."""
        frame = np.ascontiguousarray(window, dtype=np.float32)
        best = 0.0
        for start in range(0, len(frame), TEN_FRAME_SAMPLES):
            sub = frame[start : start + TEN_FRAME_SAMPLES]
            if sub.size < TEN_FRAME_SAMPLES:
                sub = np.pad(sub, (0, TEN_FRAME_SAMPLES - sub.size))
            best = max(best, float(session.process(sub)))
        return best

    def probabilities(self, wav: np.ndarray) -> np.ndarray:
        """Per-window speech probabilities, one per 512-sample window."""
        session = self.acquire_session()
        if session is self._model:
            with self._lock:
                return self._run_windows(session, wav)
        try:
            return self._run_windows(session, wav)
        finally:
            self.release_session(session)

    def _run_windows(self, model: Any, wav: np.ndarray) -> np.ndarray:
        """Reset ``model`` and score ``wav`` in fixed 512-sample windows."""
        self._reset(model)
        probs: list[float] = []
        for start in range(0, len(wav), VAD_WINDOW_SAMPLES):
            probs.append(self._score(model, wav[start : start + VAD_WINDOW_SAMPLES]))
        return np.asarray(probs, dtype=np.float64)


class _EnergyBackend:
    """Energy detector fallback: no package, no model, deterministic."""

    def __init__(self, config: VadConfig) -> None:
        self.config = config
        self.backend = "energy"

    def probabilities(self, wav: np.ndarray) -> np.ndarray:
        """Map frame energy onto a 0..1 probability with a noise-floor gate.

        The threshold is relative: the median energy of the quietest half of
        the frames sets the noise floor, and speech must be ``energy_gain``
        above it plus an absolute floor so pure digital silence never counts.
        """
        if wav.size == 0:
            return np.zeros(0, dtype=np.float64)
        n_windows = max(
            1, (len(wav) + ENERGY_WINDOW_SAMPLES - 1) // ENERGY_WINDOW_SAMPLES
        )
        energies = np.zeros(n_windows, dtype=np.float64)
        for i in range(n_windows):
            frame = wav[i * ENERGY_WINDOW_SAMPLES : (i + 1) * ENERGY_WINDOW_SAMPLES]
            energies[i] = float(np.mean(frame.astype(np.float64) ** 2))
        # The noise floor is the median of the quietest half of the frames, so
        # a file that is mostly speech still gets a floor from its quiet parts.
        # The absolute cap keeps a single loud frame (StreamVAD scores one
        # 32 ms window at a time) reading as speech instead of as its own floor.
        quiet = np.sort(energies)[: max(1, len(energies) // 2)]
        floor = min(float(np.median(quiet)), 1e-4)
        gain = max(floor * 4.0, 1e-4)
        probs = np.clip((energies - floor) / gain, 0.0, 1.0)
        return probs


def _probs_to_regions(
    probs: np.ndarray, config: VadConfig, total_samples: int
) -> list[tuple[int, int]]:
    """Turn per-window probabilities into padded, merged speech regions."""
    threshold = config.threshold
    min_speech = max(1, round(config.min_speech_ms / 32))
    min_silence = max(1, round(config.min_silence_ms / 32))
    pad = round(config.speech_pad_ms / 32)

    regions: list[tuple[int, int]] = []
    start: int | None = None
    silence = 0
    for index, prob in enumerate(probs):
        if prob >= threshold:
            if start is None:
                start = index
            silence = 0
        elif start is not None:
            silence += 1
            if silence >= min_silence:
                end = index - silence + 1
                if end - start >= min_speech:
                    regions.append((start, end))
                start = None
                silence = 0
    if start is not None and len(probs) - start >= min_speech:
        regions.append((start, len(probs)))

    # Expand by the padding and merge regions the padding made touch. The tail
    # gets the same padding as the head: without it a region that ends the file
    # loses its last padded window and the final syllable is clipped.
    expanded: list[tuple[int, int]] = []
    for start_win, end_win in regions:
        lo = max(0, (start_win - pad) * VAD_WINDOW_SAMPLES)
        hi = min(total_samples, (end_win + pad) * VAD_WINDOW_SAMPLES)
        if hi <= lo:
            continue
        if expanded and lo <= expanded[-1][1]:
            expanded[-1] = (expanded[-1][0], max(expanded[-1][1], hi))
        else:
            expanded.append((lo, hi))
    return expanded


class VAD:
    """Whole-file speech detection for the bulk path.

    Called from request threads (never the model thread, which stays free to
    decode). Silero ONNX inference on a full recording costs ~1% of realtime,
    so the serialisation inside the backend is not a bottleneck.
    """

    def __init__(self, config: VadConfig) -> None:
        self.config = config
        # Select the stateful backend from config; energy needs no session pool.
        self._stateful: _SessionPoolBackend | None = None
        if config.backend == "ten":
            self._stateful = _TenVadBackend(config)
        elif config.backend != "energy":
            self._stateful = _SileroBackend(config)
        self._energy = _EnergyBackend(config)
        self._last_backend: str | None = None
        # Counters, mirrored into /metrics.
        self.calls = 0
        self.seconds = 0.0
        self.audio_seconds = 0.0
        self.kept_seconds = 0.0

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    @property
    def trim_silence(self) -> bool:
        return self.config.trim_silence

    @property
    def load_error(self) -> str | None:
        return self._stateful.load_error if self._stateful is not None else None

    @property
    def loaded(self) -> bool:
        return True if self._stateful is None else self._stateful.loaded

    @property
    def backend(self) -> str | None:
        return self._stateful.backend if self._stateful is not None else "energy"

    def stateful(self) -> _SessionPoolBackend | None:
        """The shared stateful backend, so live streams reuse one loaded model.

        ``None`` when the configured backend is energy, which carries no state.
        """
        return self._stateful

    def bypassed(self, wav: np.ndarray) -> bool:
        """True when the clip is too short for a reliable VAD decision."""
        return len(wav) < self.config.short_bypass_s * VAD_SAMPLE_RATE

    def speech_regions(self, wav: np.ndarray) -> list[tuple[int, int]]:
        """Return ``(start, end)`` sample ranges that contain speech.

        The ranges are already expanded by ``speech_pad_ms`` and merged when the
        padding makes them touch, so they can be sliced straight out of ``wav``.
        """
        started = time.perf_counter()
        source = self._stateful if self._stateful is not None else self._energy
        try:
            probs = source.probabilities(wav)
            backend = source.backend
        except Exception:
            logger.warning(
                "%s vad failed; falling back to the energy detector",
                source.backend or "silero",
                exc_info=True,
            )
            probs = self._energy.probabilities(wav)
            backend = "energy"
        regions = _probs_to_regions(probs, self.config, len(wav))

        self.calls += 1
        self.seconds += time.perf_counter() - started
        self.audio_seconds += len(wav) / VAD_SAMPLE_RATE
        self.kept_seconds += sum(e - s for s, e in regions) / VAD_SAMPLE_RATE
        self._last_backend = backend
        return regions

    def regions(self, wav: np.ndarray, *, keep_silence: bool) -> list[tuple[int, int]]:
        """Regions to decode, in the original timeline.

        ``keep_silence=False`` returns only the speech ranges, so the silence
        between them is never decoded. ``keep_silence=True`` returns the whole
        waveform cut at every speech boundary, which keeps the transcript
        identical to a VAD-less run while still giving the splitter real pauses
        to cut on. Clips shorter than ``short_bypass_s`` are returned whole.
        """
        if self.bypassed(wav):
            return [(0, len(wav))]
        speech = self.speech_regions(wav)
        if keep_silence:
            bounds = {0, len(wav)}
            for start, end in speech:
                bounds.add(start)
                bounds.add(end)
            ordered = sorted(bounds)
            return list(itertools.pairwise(ordered))
        return speech

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "loaded": self.loaded,
            "backend": self.backend or self._last_backend,
            "trim_silence": self.trim_silence,
            "threshold": self.config.threshold,
            "speech_pad_ms": self.config.speech_pad_ms,
            "short_bypass_s": self.config.short_bypass_s,
            "calls": self.calls,
            "seconds_total": round(self.seconds, 3),
            "audio_seconds_total": round(self.audio_seconds, 3),
            "speech_seconds_total": round(self.kept_seconds, 3),
            "load_error": self.load_error,
        }


class StreamVAD:
    """Frame-by-frame speech detection for the live session.

    Feed 512-sample (32 ms) frames with :meth:`process_frame`. The detector
    latches ``has_speech`` the first time a frame crosses ``threshold`` and
    releases it only when the probability falls below ``threshold *
    negative_ratio`` for ``min_silence_ms`` — dual-threshold hysteresis, which
    stops ringback and breath noise from flickering the latch. ``silence_s``
    tracks how long the tail has been quiet, which is what the live session
    uses to end an utterance.

    Pass the shared stateful backend from a :class:`VAD` (Silero or TEN) as
    ``backend`` so every live stream borrows a session from one pool instead of
    loading a new model per WebSocket connection. With no backend (or when the
    package is not installed) it falls back to the energy detector.
    """

    def __init__(
        self, config: VadConfig, backend: _SessionPoolBackend | None = None
    ) -> None:
        self.config = config
        self._shared = backend
        self._backend: Any | None = None
        self._session: Any | None = None
        self._has_speech = False
        self._silence_windows = 0
        self._buffer = np.zeros(0, dtype=np.float32)

    @property
    def has_speech(self) -> bool:
        return self._has_speech

    @property
    def silence_s(self) -> float:
        return self._silence_windows * VAD_WINDOW_SAMPLES / VAD_SAMPLE_RATE

    def reset(self) -> None:
        """Clear all carried state (new utterance, or a buffer trim)."""
        self._has_speech = False
        self._silence_windows = 0
        self._buffer = np.zeros(0, dtype=np.float32)
        self._release()

    def _release(self) -> None:
        if (
            self._session is not None
            and self._backend is not None
            and hasattr(self._backend, "release_session")
        ):
            self._backend.release_session(self._session)
        self._session = None

    def _ensure_backend(self) -> Any:
        if self._backend is not None:
            return self._backend
        if self._shared is not None and hasattr(self._shared, "acquire_session"):
            try:
                # share_fallback=False: never take the shared model, so two
                # streams never interleave frames through one carried state.
                self._session = self._shared.acquire_session(share_fallback=False)
                self._backend = self._shared
                return self._backend
            except VadPoolExhausted:
                logger.warning(
                    "stream vad: session pool exhausted, using the energy detector"
                )
            except Exception:
                logger.warning(
                    "stream vad: vad backend unavailable, using the energy detector",
                    exc_info=True,
                )
        self._backend = _EnergyBackend(self.config)
        return self._backend

    def process_frame(self, frame: np.ndarray) -> bool:
        """Add one audio frame and return whether it counts as speech.

        Frames shorter than 512 samples are buffered until a full window is
        available; the remainder carries over to the next call.
        """
        self._buffer = np.concatenate(
            [self._buffer, np.asarray(frame, dtype=np.float32)]
        )
        spoken = False
        while len(self._buffer) >= VAD_WINDOW_SAMPLES:
            window = self._buffer[:VAD_WINDOW_SAMPLES]
            self._buffer = self._buffer[VAD_WINDOW_SAMPLES:]
            prob = self._window_probability(window)
            if prob >= self.config.threshold:
                self._has_speech = True
                self._silence_windows = 0
                spoken = True
            else:
                floor = self.config.threshold * self.config.negative_ratio
                if self._has_speech and prob < floor:
                    self._silence_windows += 1
                    if (
                        self._silence_windows
                        * VAD_WINDOW_SAMPLES
                        / VAD_SAMPLE_RATE
                        * 1000
                        >= self.config.min_silence_ms
                    ):
                        self._has_speech = False
                        self._silence_windows = 0
                elif not self._has_speech:
                    self._silence_windows = 0
        return spoken

    def _window_probability(self, window: np.ndarray) -> float:
        backend = self._ensure_backend()
        if self._session is None and hasattr(backend, "acquire_session"):
            # A reset released the session; borrow another from the pool. Never
            # the shared model: if the pool is empty, degrade to energy.
            try:
                self._session = backend.acquire_session(share_fallback=False)
            except VadPoolExhausted:
                self._backend = _EnergyBackend(self.config)
                backend = self._backend
        if hasattr(backend, "_score"):
            # The session is dedicated to this stream, so no global lock: two
            # streams scoring their own sessions never contend.
            return backend._score(self._session, window)
        return float(backend.probabilities(window)[0])
