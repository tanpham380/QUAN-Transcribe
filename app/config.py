"""Runtime configuration.

Everything is driven by environment variables so the same image works as a
GPUStack custom backend (which injects env vars and appends
``--model-path {{model_path}} --served-model-name {{model_name}} --host
{{worker_ip}} --port {{port}}``) or as a plain ``docker run``. Command line
flags, when present, win over the environment.

The checkpoint identity (``model_type``, ``architectures``, ``encoder_id``,
``frame_rate``, ``chunk_frames``, ``max_left_chunks``, ``blank_id``) is read
from the checkpoint's own ``config.json`` (or the ``model_config`` inside a
``*.pt``), never from a hardcoded repo name, so any checkpoint in the
QuanCTC / EmbeddingGemma-2 family loads without a code change.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .vad import VadConfig

DEFAULT_MODEL = "qnguyen3/QUAN-Transcribe-1.0"
DEFAULT_SERVED_NAME = "QUAN-Transcribe-1.0"

#: The model transcribes Vietnamese and accepts English code-switching.
#: ``vi-VN`` / ``vi_VN`` / ``auto`` normalize to ``vi``; ``en`` / ``english``
#: are allowed so a client can ask for the code-switched mode explicitly.
SUPPORTED_LANGUAGES = ("vi", "en")

#: Language aliases accepted on the wire, mapped onto the codes above.
LANGUAGE_ALIASES = {
    "vi": "vi",
    "vi-vn": "vi",
    "vi_vn": "vi",
    "vietnamese": "vi",
    "en": "en",
    "english": "en",
    "en-us": "en",
    "en_us": "en",
}


def normalize_language(raw: str | None) -> str | None:
    """Map a wire ``language`` value onto a supported code, or ``None``.

    ``auto``, ``none`` and empty values mean "server default" (``vi``).
    Anything else that is not a known alias raises :class:`ValueError`.
    """
    if raw is None:
        return None
    value = str(raw).strip().lower()
    if value in ("", "auto", "none"):
        return None
    code = LANGUAGE_ALIASES.get(value)
    if code is None:
        base = value.split("-")[0].split("_")[0]
        code = LANGUAGE_ALIASES.get(base)
    if code is None:
        raise ValueError(
            f"language '{raw}' is not supported; this model transcribes "
            f"Vietnamese with English code-switching (use 'vi', 'en', or omit)"
        )
    return code


class ResponseFormat(StrEnum):
    """OpenAI ``response_format`` values this server renders."""

    JSON = "json"
    TEXT = "text"
    SRT = "srt"
    VTT = "vtt"
    VERBOSE_JSON = "verbose_json"


@dataclass(frozen=True, slots=True)
class CheckpointIdentity:
    """What the checkpoint's own config says about it.

    Read from ``config.json`` (safetensors layout) or the ``model_config``
    dict inside a ``*.pt`` (torch layout). Every field is optional: an
    unreadable identity degrades to defaults instead of failing the load.
    """

    model_type: str | None = None
    architectures: tuple[str, ...] = ()
    encoder_id: str | None = None
    frame_rate: int | None = None
    chunk_frames: int | None = None
    max_left_chunks: int | None = None
    blank_id: int | None = None
    pad_token_id: int | None = None
    vocab_size: int | None = None
    sample_rate: int | None = None

    @property
    def names(self) -> tuple[str, ...]:
        """Names a client may pass as ``model``: identity names from config."""
        names = []
        if self.model_type:
            names.append(self.model_type)
        names.extend(self.architectures)
        if self.encoder_id:
            names.append(self.encoder_id)
        return tuple(names)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckpointIdentity:
        blank = data.get("blank_id")
        if blank is None:
            blank = data.get("pad_token_id")
        architectures = data.get("architectures") or ()
        return cls(
            model_type=data.get("model_type"),
            architectures=tuple(str(a) for a in architectures),
            encoder_id=data.get("encoder_id"),
            frame_rate=_as_int(data.get("frame_rate")),
            chunk_frames=_as_int(data.get("chunk_frames")),
            max_left_chunks=_as_int(data.get("max_left_chunks")),
            blank_id=_as_int(blank),
            pad_token_id=_as_int(data.get("pad_token_id")),
            vocab_size=_as_int(data.get("vocab_size")),
            sample_rate=_as_int(data.get("sample_rate")),
        )

    @classmethod
    def from_path(cls, path: str) -> CheckpointIdentity:
        """Detect the checkpoint layout from the files present and read it.

        safetensors layout: ``config.json`` next to ``model.safetensors``.
        torch layout: a single ``*.pt`` holding ``model_config``. Anything
        else yields an empty identity; the model load reports the real error.
        """
        if not path or not os.path.isdir(path):
            return cls()
        config_path = os.path.join(path, "config.json")
        if os.path.isfile(config_path):
            try:
                with open(config_path, encoding="utf-8") as handle:
                    return cls.from_dict(json.load(handle))
            except (OSError, ValueError):
                return cls()
        for name in sorted(os.listdir(path)):
            if not name.endswith(".pt"):
                continue
            try:
                import torch

                ck = torch.load(
                    os.path.join(path, name), map_location="cpu", weights_only=True
                )
                cfg = ck.get("model_config")
                if isinstance(cfg, dict):
                    return cls.from_dict(cfg)
            except Exception:
                return cls()
        return cls()


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _cuda_free_gb() -> float | None:
    """Free VRAM in GB, or ``None`` when there is no usable CUDA device.

    Never raises: torch may be absent (test env) or CUDA may be unavailable.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        free, _total = torch.cuda.mem_get_info()
        return free / 1024**3
    except Exception:
        return None


def _mps_available() -> bool:
    try:
        import torch

        return bool(
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        )
    except Exception:
        return False


def _ram_gb() -> float:
    """Total physical RAM in GB, or a conservative 8 GB when unknown."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return pages * page_size / 1024**3
    except (AttributeError, OSError, ValueError):
        return 8.0


def _silero_installed() -> bool:
    try:
        import silero_vad  # noqa: F401

        return True
    except Exception:
        return False


def _kenlm_ready(model_path: str, lm_path: str | None) -> bool:
    """True when kenlm imports and a ``.bin``/``.arpa`` LM file exists."""
    try:
        import kenlm  # noqa: F401
    except Exception:
        return False
    source = lm_path or os.path.join(model_path, "lm")
    if os.path.isdir(source):
        return any(name.endswith((".bin", ".arpa")) for name in os.listdir(source))
    return os.path.isfile(source) and source.endswith((".bin", ".arpa"))


def auto_tune(settings: Settings) -> Settings:
    """Fill every unset knob from hardware and checkpoint probes.

    Operators only set the core env vars (``MODEL``, ``HOST``, ``PORT``,
    ``DEVICE``, ``API_KEY``, ``HF_TOKEN``, ``LOG_LEVEL``); everything else is
    resolved once at startup from the machine and the checkpoint's own
    ``config.json``. An explicit env var always wins: a knob is only tuned
    when its variable is absent. See ``docs/research/python-rebuild-spec.md``.
    """
    overrides: dict[str, Any] = {}

    free_vram = _cuda_free_gb()
    if _get("DEVICE") is None:
        if free_vram is not None:
            overrides["device"] = "cuda"
        elif _mps_available():
            overrides["device"] = "mps"
        else:
            overrides["device"] = "cpu"
    is_cuda = (overrides.get("device") or settings.device or "").startswith("cuda")
    vram = free_vram or 0.0

    identity = CheckpointIdentity.from_path(settings.model_path)
    if (
        _get("STREAM_STEP_SECONDS") is None
        and identity.chunk_frames
        and identity.frame_rate
    ):
        overrides["stream_step_seconds"] = identity.chunk_frames / identity.frame_rate
    if _get("LEFT_CHUNKS") is None:
        overrides["left_chunks"] = identity.max_left_chunks or 8

    if _get("BATCH_SECONDS") is None:
        overrides["batch_seconds"] = (
            min(600.0, max(60.0, float(int(vram * 25)))) if is_cuda else 60.0
        )
    if _get("SUBBATCH_SECONDS") is None:
        overrides["subbatch_seconds"] = (
            (60.0 if vram >= 12 else 30.0) if is_cuda else 30.0
        )
    if _get("MICROBATCH_MAX_WAIT_MS") is None:
        overrides["microbatch_max_wait_ms"] = 20.0 if is_cuda else 10.0
    if _get("MICROBATCH_MAX_REQUESTS") is None:
        overrides["microbatch_max_requests"] = 8 if is_cuda else 4
    if is_cuda and _get("LENGTH_BUCKETS") is None and _flag("TORCH_COMPILE", False):
        # Fixed buckets keep the forward shape stable for torch.compile / CUDA
        # Graphs on GPU. Without a compiled graph they are pure padding waste,
        # so they only turn on when TORCH_COMPILE=1. On CPU they always stay off.
        overrides["length_buckets"] = (1.0, 2.0, 4.0, 8.0, 15.0, 30.0)
    if _get("VAD_POOL_SIZE") is None:
        # One pooled Silero session per live WebSocket, with a floor of four so a
        # small deployment still has headroom for bursts and replay streams.
        overrides["vad_pool_size"] = max(4, settings.max_ws_sessions)
    if _get("MAX_QUEUE") is None:
        overrides["max_queue"] = max(32, min(512, int(_ram_gb() * 16)))
    if _get("MAX_INFLIGHT_REQUESTS") is None:
        # The queue already bounds total audio; admission follows it so a burst
        # waits in queue instead of meeting a small 503 cap.
        overrides["max_inflight_requests"] = overrides.get(
            "max_queue", settings.max_queue
        )
    if settings.use_vad and _get("VAD_THRESHOLD") is None:
        overrides["vad_threshold"] = 0.5 if _silero_installed() else 0.01
    if _get("USE_LM") is None:
        overrides["use_lm"] = _kenlm_ready(settings.model_path, settings.lm_path)
    if _get("SERVED_MODEL_NAME") is None and _get("MODEL_NAME") is None:
        path = settings.model_path.replace("\\", "/").rstrip("/")
        name = path.rsplit("/", 1)[-1]
        if name:
            overrides["served_model_name"] = name

    return settings.merge(**overrides) if overrides else settings


def _get(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _flag(name: str, default: bool) -> bool:
    raw = _get(name)
    if raw is None:
        return default
    return raw.lower() in ("1", "true", "yes", "y", "on")


def _maybe_int(name: str, default: int | None = None) -> int | None:
    raw = _get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _maybe_float(name: str, default: float | None = None) -> float | None:
    raw = _get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _maybe_str(name: str) -> str | None:
    return _get(name)


def _buckets_from_env() -> tuple[float, ...] | None:
    """Parse ``LENGTH_BUCKETS="1,2,4,8,15,30"`` into seconds, or ``None``."""
    raw = _get("LENGTH_BUCKETS")
    if not raw:
        return None
    try:
        values = tuple(float(part) for part in raw.split(",") if part.strip())
    except ValueError:
        return None
    return values or None


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable server settings."""

    # --- model ---------------------------------------------------------------
    # Either a Hugging Face repo id or a local directory. GPUStack passes the
    # downloaded model directory through ``--model-path`` / ``{{model_path}}``.
    model_path: str = DEFAULT_MODEL
    served_model_name: str = DEFAULT_SERVED_NAME
    device: str | None = None
    hf_token: str | None = None
    #: Cache directory for Hugging Face downloads. Never inside ``model_path``:
    #: GPUStack may mount it read-only.
    hf_home: str | None = None
    preload: bool = True

    # --- decoding ------------------------------------------------------------
    #: Decode with the bundled 4-gram KenLM by default (CTC prefix beam search).
    use_lm: bool = False
    #: A local KenLM ``.bin``/``.arpa`` file, or a directory laid out like the
    #: model repo's ``lm/`` folder. Overrides ``use_lm`` when set.
    lm_path: str | None = None
    #: LM weight and word-insertion bonus. ``None`` (the default) keeps the
    #: values from the LM's own ``lm_config.json``, else the ones the
    #: checkpoint family was tuned with (0.3 / 1.0 for QUAN-Transcribe-1.0,
    #: 0.35 / 1.5 for VieGem-ASR).
    lm_alpha: float | None = None
    lm_beta: float | None = None
    #: Beams kept by the beam search. Ignored when no LM is loaded.
    beam_width: int = 32
    #: Which CTC beam-search backend decodes with a language model: ``kenlm``
    #: (the Python decoder in ``quan_transcribe/lm.py``), ``pyctcdecode`` (C++
    #: beam that releases the GIL), or ``k2`` (C++/CUDA prefix beam). P1 decides
    #: by benchmark; the default stays ``kenlm`` until a replacement passes the
    #: parity bar (unit-sequence exact on >= 99% of utterances, else WER delta
    #: <= 0.5%).
    lm_backend: str = "kenlm"
    #: How many past 0.48 s chunks the reader may attend to in streaming mode.
    #: ``None`` means "all of them" (best accuracy, unbounded context).
    left_chunks: int | None = None
    #: Long recordings are cut into pieces of at most this many seconds, at a
    #: quiet point, which also become the reported segments.
    chunk_seconds: float = 30.0

    # --- voice activity detection -------------------------------------------
    #: Skip decoding silence and cut pieces on real pauses instead of the
    #: quietest 50 ms window. Real call audio is mostly silence (a measured
    #: 90 s voicemail had 7 s of speech), so this is the single biggest win for
    #: long recordings. See ``app/vad.py``. Requires the ``vad`` extra; when the
    #: package is missing the server logs a warning and falls back to
    #: energy-based splitting.
    use_vad: bool = False
    #: Speech probability above which a 32 ms window counts as speech.
    vad_threshold: float = 0.5
    #: Shortest run of speech worth keeping, and the silence that ends it (ms).
    #: 120 ms keeps one short Vietnamese syllable; see ``docs/rules/asr.md``.
    vad_min_speech_ms: int = 120
    vad_min_silence_ms: int = 300
    #: Padding around every speech region (ms). Silero defaults to 30 ms, which
    #: clips the first syllable of a region for this encoder; 250 ms keeps it.
    vad_speech_pad_ms: int = 250
    #: When true, silence is dropped before decoding (faster, model returns ""
    #: for it anyway). When false, silence is kept and VAD only supplies cut
    #: points, which is bit-for-bit the VAD-less transcript.
    vad_trim_silence: bool = True
    #: Clips shorter than this many seconds skip VAD entirely: there is not
    #: enough audio for a reliable decision, so the whole clip is decoded.
    vad_short_bypass_s: float = 4.0
    #: Size of the pooled Silero session pool for live streams. ``None`` lets
    #: ``auto_tune`` derive it as ``max(4, MAX_WS_SESSIONS)``. When the pool is
    #: exhausted a new stream degrades to the energy backend instead of sharing
    #: carried state, so two streams never interleave through one model.
    vad_pool_size: int | None = None
    #: Which VAD backend produces speech probabilities: ``silero`` (default),
    #: ``ten`` (TEN VAD, ~1 ms/frame, stronger on noisy telephony), or ``energy``
    #: (the dependency-free fallback). Parity bar vs Silero: region IoU >= 0.95
    #: and endpoint timing within 50 ms on ``samples/``.
    vad_backend: str = "silero"
    #: Padding budget per forward pass; lower it if you run out of VRAM.
    batch_seconds: float = 600.0
    #: Longest single forward pass, in audio seconds (the padded cost `k * n`).
    #: A large file becomes several launches, and the scheduler can serve a
    #: live request *between* them; without a cap one big file is one
    #: uninterruptible pass. ``0`` keeps `batch_seconds` as the only bound.
    #: On CPU batching is near-neutral for throughput (torch already uses every
    #: core per op) but a long pass visibly stalls live audio, so the CPU
    #: profiles set this; on GPU one 30 s piece is a few ms, so it can stay off.
    subbatch_seconds: float = 0.0
    #: Overlap (seconds) required between two concurrent requests before they are
    #: merged into one padded forward pass. Padding every piece in a batch to the
    #: longest one only pays off when the extra compute is less than the time a
    #: second launch would waste leaving the GPU idle, so this is the knob that
    #: trades throughput for latency. 0 disables cross-request batching entirely.
    microbatch_seconds: float = 0.15
    #: Cap on how long a request waits for companions to batch with. Bounds the
    #: added latency when there is no concurrent traffic.
    microbatch_max_wait_ms: float = 20.0
    #: Up to this many concurrent requests' pieces are packed into one batch.
    microbatch_max_requests: int = 8
    #: Backpressure for the decode queue: the most audio pieces that may be
    #: waiting at once. When full, new bulk requests are refused with a 503
    #: instead of piling up latency. ``0`` disables the cap (unbounded).
    max_queue: int = 256
    #: Backpressure for interactive (streaming) jobs. ``0`` disables the cap.
    max_interactive: int = 64
    #: How long the core lingers to gather concurrent live window steps of the
    #: same decode signature into one batched forward pass. ``0`` disables live
    #: batching (each step runs alone). Batching only pays off with several
    #: concurrent streams; a single microphone pays this as added latency.
    interactive_window_ms: float = 5.0
    #: Worker threads for the KenLM beam-search pool (CPU decode off the model
    #: thread). The pool queue is bounded by ``deferred_pool_max_inflight``.
    deferred_pool_workers: int = 2
    #: How many LM batches may hold log-probs in RAM at once. The model thread
    #: waits on this semaphore before launching the next LM batch, so a burst
    #: cannot pile up unbounded ``(B, T, V)`` arrays. ``0`` disables the bound.
    deferred_pool_max_inflight: int = 4
    #: Fixed length buckets (seconds) for bulk padding, ready for torch.compile
    #: / CUDA Graphs. ``None`` (default) pads to the longest piece in the batch.
    #: When set, each piece is padded up to the next bucket so the forward shape
    #: is stable; the reported timestamps keep the original span. ``auto_tune``
    #: only turns these on for CUDA when ``TORCH_COMPILE=1``, because buckets
    #: without a compiled graph are pure padding waste.
    length_buckets: tuple[float, ...] | None = None
    #: Compile the model forward with ``torch.compile`` (P1). Buckets and CUDA
    #: Graphs only pay off when this is on, so ``auto_tune`` gates them on it.
    torch_compile: bool = False
    #: Allow TF32 matmuls on Ampere and later. Faster, with a small precision
    #: cost that a CTC model tolerates. Set false for bit-exact FP32 math.
    tf32: bool = True
    #: CPU worker threads for the CPU profile. ``None`` lets torch pick, which
    #: it derives from the visible core count.
    cpu_threads: int | None = None

    # --- live streaming ------------------------------------------------------
    #: Silence, in seconds, that ends an utterance in streaming mode.
    endpoint_s: float = 0.8
    #: Hard cap on a single streaming utterance before it is cut at a quiet point.
    max_utterance_s: float = 30.0
    #: Audio fed per streaming step. 0.48 s is exactly one encoder chunk.
    stream_step_seconds: float = 0.48
    #: Reject streams longer than this, as a safety valve.
    max_stream_seconds: float = 3600.0
    #: Streaming encoder-cache strategy. ``windowed`` (default) recomputes the
    #: ``left + 2`` chunk window every step. ``hybrid`` caches the encoder conv
    #: state + K/V and the post-mix hidden store (1.78 MiB/session FP32) and
    #: recomputes only the cheap reader, cutting per-step encoder work ~10x.
    #: ``full`` also caches the reader. The cache is parity-gated against the
    #: windowed path before it becomes the default.
    stream_cache: str = "windowed"

    # --- speaker diarization (optional, metadata only) ------------------------
    #: Label segments with a speaker id. Never edits the transcript text.
    diarization_enabled: bool = False
    #: Speaker-embedding model: a directory or file the diarizer can load.
    diarization_model: str | None = None
    diarization_min_speakers: int = 1
    diarization_max_speakers: int = 8

    # --- shutdown -------------------------------------------------------------
    #: How long ``EngineCore.stop()`` keeps draining queued work before failing
    #: the remaining waiters with ``EngineBusyError``.
    shutdown_drain_seconds: float = 5.0

    # --- http -----------------------------------------------------------------
    host: str = "0.0.0.0"
    port: int = 8000
    api_key: str | None = None
    cors_origins: tuple[str, ...] = ("*",)
    max_upload_mb: int = 200
    #: How many uploads may be decoded and waiting for the model at once. Each
    #: one holds its waveform in RAM (``MAX_UPLOAD_MB`` at worst), so this is the
    #: admission control that keeps a burst from exhausting memory before the
    #: decode queue ever sees the work. ``0`` disables the cap.
    max_inflight_requests: int = 8
    #: Hard cap on concurrent WebSocket live streams. Over the cap the server
    #: refuses the connection before ``session.created`` with ``server_busy``
    #: (close 1013), so a burst of microphones cannot pile up undecoded audio.
    #: ``0`` disables the cap.
    max_ws_sessions: int = 32
    #: Wall-clock timeout for the ffmpeg decode subprocess. A malformed or
    #: pathological file that would otherwise hang a threadpool thread forever
    #: is killed and surfaces as ``AudioDecodeError`` -> HTTP 400.
    ffmpeg_timeout_s: float = 60.0
    log_level: str = "info"

    @property
    def supports_lm(self) -> bool:
        """True when the deployment was asked to load a KenLM model."""
        return self.use_lm or bool(self.lm_path)

    @property
    def vad(self) -> VadConfig:
        """The VAD tuning as a frozen :class:`~app.vad.VadConfig`."""
        from .vad import VadConfig

        return VadConfig(
            enabled=self.use_vad,
            threshold=self.vad_threshold,
            min_speech_ms=self.vad_min_speech_ms,
            min_silence_ms=self.vad_min_silence_ms,
            speech_pad_ms=self.vad_speech_pad_ms,
            trim_silence=self.vad_trim_silence,
            short_bypass_s=self.vad_short_bypass_s,
            pool_size=self.vad_pool_size,
            backend=self.vad_backend,
        )

    @property
    def lm_source(self) -> str:
        """A human-readable description of which LM is used."""
        if self.lm_path:
            return self.lm_path
        if self.use_lm:
            return "bundled lm/ from the model repo"
        return "none (greedy decoding)"

    @property
    def batching_summary(self) -> str:
        """A one-line description of the scheduler settings, for the startup log."""
        if self.microbatch_seconds <= 0:
            return "interactive priority, coalescing off"
        queue = "unbounded" if not self.max_queue else f"cap {self.max_queue}"
        return (
            f"coalescing window {self.microbatch_max_wait_ms:.0f}ms, "
            f"max_requests {self.microbatch_max_requests}, queue {queue}"
        )

    @property
    def profile(self) -> str:
        """The hardware profile this configuration looks tuned for.

        Derived rather than declared: ``cpu`` when a device was pinned to the
        CPU, ``cuda``/``mps`` when one was pinned explicitly, and ``auto`` when
        the device is left to the model's own detection.
        """
        device = (self.device or "auto").lower()
        if device.startswith(("cuda", "rocm")):
            return "cuda"
        if device.startswith(("cpu", "mps")):
            return device.split(":")[0]
        return "auto"

    def tuned_summary(self) -> dict[str, Any]:
        """The knobs :func:`auto_tune` resolves, for the startup log line."""
        return {
            "device": self.device,
            "stream_step_seconds": self.stream_step_seconds,
            "left_chunks": self.left_chunks,
            "batch_seconds": self.batch_seconds,
            "subbatch_seconds": self.subbatch_seconds,
            "microbatch_max_wait_ms": self.microbatch_max_wait_ms,
            "microbatch_max_requests": self.microbatch_max_requests,
            "max_queue": self.max_queue,
            "max_inflight_requests": self.max_inflight_requests,
            "max_ws_sessions": self.max_ws_sessions,
            "deferred_pool_max_inflight": self.deferred_pool_max_inflight,
            "torch_compile": self.torch_compile,
            "length_buckets": self.length_buckets,
            "use_vad": self.use_vad,
            "vad_threshold": self.vad_threshold,
            "vad_pool_size": self.vad_pool_size,
            "use_lm": self.use_lm,
            "lm_backend": self.lm_backend,
            "served_model_name": self.served_model_name,
            "vad_backend": self.vad_backend,
            "stream_cache": self.stream_cache,
        }

    @classmethod
    def from_env(cls) -> Settings:
        origins = _get("CORS_ORIGINS", "*")
        return cls(
            model_path=_get("MODEL_PATH") or _get("QUAN_MODEL") or DEFAULT_MODEL,
            served_model_name=(
                _get("SERVED_MODEL_NAME") or _get("MODEL_NAME") or DEFAULT_SERVED_NAME
            ),
            device=_maybe_str("DEVICE"),
            hf_token=_get("HF_TOKEN"),
            hf_home=_get("HF_HOME"),
            preload=_flag("PRELOAD", True),
            use_lm=_flag("USE_LM", bool(_get("LM_PATH"))),
            lm_path=_maybe_str("LM_PATH"),
            lm_alpha=_maybe_float("LM_ALPHA"),
            lm_beta=_maybe_float("LM_BETA"),
            beam_width=_maybe_int("BEAM_WIDTH", 32) or 32,
            lm_backend=(_maybe_str("LM_BACKEND") or "kenlm").lower(),
            left_chunks=_maybe_int("LEFT_CHUNKS"),
            chunk_seconds=_maybe_float("CHUNK_SECONDS", 30.0) or 30.0,
            use_vad=_flag("USE_VAD", False),
            vad_threshold=_maybe_float("VAD_THRESHOLD", 0.5) or 0.5,
            vad_min_speech_ms=_maybe_int("VAD_MIN_SPEECH_MS", 120) or 120,
            vad_min_silence_ms=_maybe_int("VAD_MIN_SILENCE_MS", 300) or 300,
            vad_speech_pad_ms=_maybe_int("VAD_SPEECH_PAD_MS", 250) or 0,
            vad_trim_silence=_flag("VAD_TRIM_SILENCE", True),
            vad_short_bypass_s=_maybe_float("VAD_SHORT_BYPASS_S", 4.0) or 4.0,
            vad_pool_size=_maybe_int("VAD_POOL_SIZE"),
            vad_backend=(_maybe_str("VAD_BACKEND") or "silero").lower(),
            batch_seconds=_maybe_float("BATCH_SECONDS", 600.0) or 600.0,
            subbatch_seconds=_maybe_float("SUBBATCH_SECONDS", 0.0) or 0.0,
            microbatch_seconds=_maybe_float("MICROBATCH_SECONDS", 0.15) or 0.0,
            # ``or 20.0`` would swallow a deliberate 0 (batching without wait),
            # so the wait uses the raw parsed value.
            microbatch_max_wait_ms=_maybe_float("MICROBATCH_MAX_WAIT_MS", 20.0),
            microbatch_max_requests=_maybe_int("MICROBATCH_MAX_REQUESTS", 8) or 1,
            max_queue=_maybe_int("MAX_QUEUE", 256) or 0,
            max_interactive=_maybe_int("MAX_INTERACTIVE", 64) or 0,
            interactive_window_ms=_maybe_float("INTERACTIVE_WINDOW_MS", 5.0),
            deferred_pool_workers=_maybe_int("DEFERRED_POOL_WORKERS", 2) or 2,
            deferred_pool_max_inflight=_maybe_int("DEFERRED_POOL_MAX_INFLIGHT", 4),
            length_buckets=_buckets_from_env(),
            torch_compile=_flag("TORCH_COMPILE", False),
            tf32=_flag("TF32", True),
            cpu_threads=_maybe_int("CPU_THREADS"),
            endpoint_s=_maybe_float("ENDPOINT_SECONDS", 0.8) or 0.8,
            max_utterance_s=_maybe_float("MAX_UTTERANCE_SECONDS", 30.0) or 30.0,
            stream_step_seconds=_maybe_float("STREAM_STEP_SECONDS", 0.48) or 0.48,
            max_stream_seconds=_maybe_float("MAX_STREAM_SECONDS", 3600.0) or 3600.0,
            stream_cache=(_maybe_str("STREAM_CACHE") or "windowed").lower(),
            diarization_enabled=_flag("DIARIZATION_ENABLED", False),
            diarization_model=_maybe_str("DIARIZATION_MODEL"),
            diarization_min_speakers=_maybe_int("DIARIZATION_MIN_SPEAKERS", 1) or 1,
            diarization_max_speakers=(_maybe_int("DIARIZATION_MAX_SPEAKERS", 8) or 8),
            shutdown_drain_seconds=(_maybe_float("SHUTDOWN_DRAIN_SECONDS", 5.0) or 5.0),
            host=_get("HOST", "0.0.0.0"),
            port=_maybe_int("PORT", 8000) or 8000,
            api_key=_get("API_KEY"),
            cors_origins=tuple(o.strip() for o in origins.split(",") if o.strip()),
            max_upload_mb=_maybe_int("MAX_UPLOAD_MB", 200) or 200,
            max_inflight_requests=_maybe_int("MAX_INFLIGHT_REQUESTS", 8) or 0,
            max_ws_sessions=_maybe_int("MAX_WS_SESSIONS", 32),
            ffmpeg_timeout_s=_maybe_float("FFMPEG_TIMEOUT_S", 60.0) or 60.0,
            log_level=(_get("LOG_LEVEL", "info") or "info").lower(),
        )

    def merge(self, **overrides: Any) -> Settings:
        """Return a copy with the non-``None`` overrides applied."""
        clean = {k: v for k, v in overrides.items() if v is not None}
        known = {f.name for f in fields(self)}
        unknown = set(clean) - known
        if unknown:
            raise TypeError(f"unknown setting(s): {sorted(unknown)}")
        return replace(self, **clean)
