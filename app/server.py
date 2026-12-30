"""OpenAI-compatible ASR server for QUAN-Transcribe.

Endpoints
---------
``POST /v1/audio/transcriptions``
    OpenAI-compatible transcription. Supports the ``text``, ``json``,
    ``verbose_json``, ``srt`` and ``vtt`` response formats, and streams
    Server-Sent Events when ``stream=true``.
``GET  /v1/models``, ``GET /v1/models/{model}``
    Model listing, so GPUStack's default ``/v1/models`` health check passes.
``GET  /health``
    Readiness probe reporting the real model state.
``GET  /metrics``
    Counters plus a realtime factor.
``WS   /v1/realtime``
    OpenAI Realtime transcription: two-way config negotiation
    (``session.created`` / ``session.update`` / ``session.updated``), buffered
    audio append/commit/clear, and per-utterance transcription events.
``WS   /v1/audio/transcriptions/stream``
    Deprecated raw-binary shim: audio in, JSON transcription events out.
``GET  /samples``, ``GET /samples/{filename}``
    The bundled sample audio for demos.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import json
import logging
import secrets
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, File, Form, Request, UploadFile, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .audio import (
    SAMPLE_RATE,
    AudioDecodeError,
    Segment,
    decode_audio_bytes,
    decode_g711,
    to_16k_mono,
)
from .config import CheckpointIdentity, Settings, auto_tune, normalize_language
from .core import EngineBusyError
from .engine import EngineNotReady, StreamEvent, TranscriptionEngine
from .formats import MEDIA_TYPES, merge_segments_by_sentence, render
from .schemas import (
    APIError,
    RealtimeSessionConfig,
    TranscriptionParams,
    parse_session_update,
    parse_transcription_form,
)
from .vad import VadConfig

logger = logging.getLogger("quan_asr")

settings = auto_tune(Settings.from_env())
engine = TranscriptionEngine(settings)

#: Extra model names OpenAI clients tend to send.
_ALIASES = {
    "whisper-1",
    "quan-transcribe",
    "quan-transcribe-1.0",
    "quan-asr",
    "quan-asr-server",
}
_active_websockets = 0
#: Guards ``_active_websockets`` so two simultaneous connects cannot both pass
#: the admission cap, and lets the shutdown drain iterate a stable snapshot.
_ws_admission_lock = threading.Lock()
#: Live WebSocket connections past ``session.created``, for graceful drain.
_live_sockets: set[WebSocket] = set()
#: Set once the server starts shutting down; new connections are refused.
_shutting_down = False

#: The checkpoint identity, read from the model's own config.json at startup.
#: Empty when the model is a repo id that has not been downloaded yet.
identity = CheckpointIdentity()

#: Chunk size for the bounded upload read; small enough that a truncated body
#: is detected without ever buffering it whole.
_UPLOAD_CHUNK = 1 << 20


class _InflightLimiter:
    """Admission control for buffered transcriptions.

    ``MAX_QUEUE`` bounds audio *pieces* inside the engine, which is too late to
    protect memory: every accepted upload already holds its decoded waveform.
    This caps how many requests may be decoded-and-waiting at once, so a burst is
    refused with a fast ``503`` instead of an OOM.

    A plain counter rather than an ``asyncio.Semaphore``: the slot is refused
    immediately by design (the client retries), so there is nothing to wait for,
    and a counter has no event-loop affinity to worry about.
    """

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._active = 0

    @property
    def active(self) -> int:
        return self._active

    def acquire(self) -> None:
        if self.limit <= 0:
            return
        if self._active >= self.limit:
            raise APIError(
                f"too many transcriptions in flight (limit {self.limit}); retry shortly",
                status_code=503,
                code="server_busy",
                error_type="server_error",
                headers={"Retry-After": "1"},
            )
        self._active += 1

    def release(self) -> None:
        if self.limit > 0 and self._active > 0:
            self._active -= 1

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        self.acquire()
        try:
            yield
        finally:
            self.release()


inflight = _InflightLimiter(settings.max_inflight_requests)


# --------------------------------------------------------------------------- #
# lifespan
# --------------------------------------------------------------------------- #


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    global identity, _shutting_down, _active_websockets
    # A fresh server starts accepting again: clear any shutdown flag and stale
    # socket registry left by a previous lifespan (tests re-enter it repeatedly).
    _shutting_down = False
    _live_sockets.clear()
    _active_websockets = 0
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    identity = await run_in_threadpool(
        CheckpointIdentity.from_path, settings.model_path
    )
    logger.info(
        "starting QUAN-ASR Server %s (model=%s, device=%s, preload=%s, encoder=%s)",
        __version__,
        settings.model_path,
        settings.device or "auto",
        settings.preload,
        identity.encoder_id or "unknown",
    )
    # One structured line with every resolved knob, so an operator can see
    # what auto_tune chose without reading the code.
    logger.info(
        "effective config: %s", json.dumps(settings.tuned_summary(), sort_keys=True)
    )
    if settings.preload:
        # Load before the first request is served: the port opens only once the
        # model is ready, so /health and the first transcription always agree.
        try:
            await run_in_threadpool(engine.load)
            await run_in_threadpool(engine.warmup)
            logger.info("model preload and warmup complete; engine is ready")
        except EngineNotReady as exc:
            # The same card and the same weights will fail again, so do not
            # serve half-loaded: exit and let the supervisor restart.
            logger.error("model preload failed: %s", exc)
            raise SystemExit(1) from exc
    else:
        logger.info("preload disabled; the model loads on the first request")

    try:
        yield
    finally:
        _shutting_down = True
        # Graceful drain: tell every live socket the server is going away, give
        # in-flight streams SHUTDOWN_DRAIN_SECONDS to finish, then close the rest.
        await _drain_live_sockets()
        engine.close()
        logger.info("shutdown complete")


async def _drain_live_sockets() -> None:
    """Send ``session.closing`` to live sockets, drain, then close the rest."""
    sockets = list(_live_sockets)
    for ws in sockets:
        with contextlib.suppress(Exception):
            await ws.send_json(
                {"type": "session.closing", "reason": "server is shutting down"}
            )
    deadline = time.monotonic() + settings.shutdown_drain_seconds
    while _active_websockets > 0 and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    for ws in list(_live_sockets):
        with contextlib.suppress(Exception):
            await ws.close(code=1001)


app = FastAPI(
    title="QUAN-ASR Server",
    version=__version__,
    description=(
        "OpenAI-compatible speech-to-text API for QUAN-Transcribe-1.0 and "
        "VieGem-ASR (Vietnamese, offline and streaming)."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins) or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _access_log(request: Request, call_next) -> Response:
    """One line per HTTP request so operators can watch traffic and latency."""
    started = time.monotonic()
    response = await call_next(request)
    logger.info(
        "%s %s -> %d %.0fms",
        request.method,
        request.url.path,
        response.status_code,
        (time.monotonic() - started) * 1000,
    )
    return response


# --------------------------------------------------------------------------- #
# error handling
# --------------------------------------------------------------------------- #


@app.exception_handler(APIError)
async def _api_error_handler(_: Request, exc: APIError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=exc.to_payload(),
        headers=exc.headers or None,
    )


@app.exception_handler(StarletteHTTPException)
async def _http_error_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    error = APIError(
        str(exc.detail),
        status_code=exc.status_code,
        code="not_found" if exc.status_code == 404 else None,
        error_type="invalid_request_error" if exc.status_code < 500 else "server_error",
    )
    return JSONResponse(status_code=exc.status_code, content=error.to_payload())


@app.exception_handler(RequestValidationError)
async def _validation_error_handler(
    _: Request, exc: RequestValidationError
) -> JSONResponse:
    error = APIError(f"invalid request: {exc.errors()}", code="invalid_request_body")
    return JSONResponse(status_code=400, content=error.to_payload())


def _token_matches(token: str) -> bool:
    """Compare a presented token with the configured key in constant time."""
    expected = settings.api_key or ""
    return hmac.compare_digest(token.encode("utf-8"), expected.encode("utf-8"))


def require_api_key(request: Request) -> None:
    """Enforce ``API_KEY`` when one is configured, mirroring OpenAI bearer auth."""
    if not settings.api_key:
        return
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    if not token:
        token = request.headers.get("x-api-key", "").strip()
    if not _token_matches(token):
        raise APIError(
            "invalid API key",
            status_code=401,
            code="invalid_api_key",
            error_type="authentication_error",
        )


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _model_payload() -> dict[str, Any]:
    return {
        "id": settings.served_model_name,
        "object": "model",
        "created": int(engine.loaded_at or time.time()),
        "owned_by": "quan-transcribe",
        "language": "vi",
        "encoder_id": identity.encoder_id,
    }


def _accepted_model_names() -> set[str]:
    """Every ``model`` value this deployment answers to.

    The served name, the repo id, the basename of a local model directory, the
    Whisper alias, and the identity names from the checkpoint's config.json.
    Filesystem-derived names are skipped when the path contains ``..``.
    """
    accepted = {settings.served_model_name.lower(), settings.model_path.lower()}
    accepted |= _ALIASES
    path = settings.model_path.replace("\\", "/").rstrip("/")
    parts = path.split("/")
    if ".." not in parts:
        accepted.add(parts[-1].lower())
    accepted |= {name.lower() for name in identity.names}
    return accepted


def _check_model(requested: str | None) -> None:
    """Reject a ``model`` value that is not this deployment."""
    if not requested or not requested.strip():
        return
    if requested.strip().lower() not in _accepted_model_names():
        raise APIError(
            f"the model '{requested}' does not exist; this server serves "
            f"'{settings.served_model_name}'",
            status_code=404,
            code="model_not_found",
            param="model",
        )


def _decode_upload(data: bytes) -> np.ndarray:
    try:
        wav, sr = decode_audio_bytes(data, timeout=settings.ffmpeg_timeout_s)
    except AudioDecodeError as exc:
        raise APIError(str(exc), code="invalid_audio_file") from exc
    wav = to_16k_mono(wav, sr)
    if wav.size == 0:
        raise APIError("the uploaded file contains no audio", code="invalid_audio_file")
    return wav


async def _read_upload(file: UploadFile) -> bytes:
    """Buffer an upload, refusing it as soon as it passes ``MAX_UPLOAD_MB``.

    Reading in chunks matters: ``await file.read()`` materialises the whole body
    before the size check can run, so a 200 MB limit would not stop a 2 GB
    upload from being held in memory first.
    """
    max_bytes = settings.max_upload_mb * 1024 * 1024
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_UPLOAD_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise APIError(
                f"the audio file exceeds the {settings.max_upload_mb} MB limit",
                status_code=413,
                code="payload_too_large",
            )
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise APIError("the uploaded file is empty", code="invalid_audio_file")
    return data


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _shape_segments(
    segments: list[Segment], params: TranscriptionParams
) -> list[Segment]:
    """Merge model cut points that fell mid-sentence, for the timed formats."""
    if params.response_format in ("srt", "vtt", "verbose_json") or (
        params.wants_timestamps
    ):
        return merge_segments_by_sentence(segments)
    return segments


def _language_of(params: TranscriptionParams) -> str:
    return params.language or "vi"


# --------------------------------------------------------------------------- #
# routes
# --------------------------------------------------------------------------- #

_ROOT_DIR = Path(__file__).resolve().parent.parent
_SAMPLES_DIR = _ROOT_DIR / "samples"

_SAMPLE_FILES = {
    "voicemail-90s.mp3": {
        "id": "voicemail",
        "name": "Voicemail nhà mạng (90s)",
        "duration": "90.2s",
        "size": "352 KB",
    },
    "sales-call-72s.mp3": {
        "id": "sales-call",
        "name": "Cuộc gọi tư vấn (73s)",
        "duration": "72.7s",
        "size": "568 KB",
    },
}


@app.get("/samples", include_in_schema=False)
async def list_samples() -> list[dict[str, Any]]:
    samples = [
        {"filename": filename, **meta}
        for filename, meta in _SAMPLE_FILES.items()
        if (_SAMPLES_DIR / filename).is_file()
    ]
    return samples


@app.get("/samples/{filename}", include_in_schema=False)
async def get_sample(filename: str) -> FileResponse:
    if filename not in _SAMPLE_FILES:
        raise StarletteHTTPException(status_code=404, detail="sample not found")
    path = _SAMPLES_DIR / filename
    if not path.is_file():
        raise StarletteHTTPException(status_code=404, detail="sample file not found")
    return FileResponse(path, media_type="audio/mpeg")


@app.get("/health")
async def health(response: Response, ready: bool = False) -> dict[str, Any]:
    loaded = bool(engine.is_loaded)
    err = engine.load_error
    is_ready = loaded and not err
    # If caller specifically requested readiness check (e.g. ?ready=true) or there's a hard error:
    if (not loaded and err) or (ready and not is_ready):
        response.status_code = 503
    return {
        "status": "ok" if is_ready else ("error" if err else "loading"),
        "model": settings.served_model_name,
        "device": (
            engine.describe_device() if loaded else (settings.device or "unknown")
        ),
        "language": "vi",
        "loaded": loaded,
        "loading": bool(getattr(engine, "is_loading", False)),
        "ready": is_ready,
        "error": err,
    }


@app.get("/ready", include_in_schema=False)
@app.get("/readyz", include_in_schema=False)
async def ready_probe(response: Response) -> dict[str, Any]:
    """Readiness probe: returns 200 when model is loaded and ready, 503 when loading or failed."""
    loaded = bool(engine.is_loaded)
    err = engine.load_error
    is_ready = loaded and not err
    if not is_ready:
        response.status_code = 503
        return {
            "ready": False,
            "status": "error" if err else "loading",
            "error": err,
            "message": (
                f"model failed to load: {err}"
                if err
                else f"model '{settings.served_model_name}' is currently loading weights"
            ),
        }
    return {"ready": True, "status": "ok", "model": settings.served_model_name}


@app.get("/live", include_in_schema=False)
@app.get("/livez", include_in_schema=False)
async def live_probe() -> dict[str, Any]:
    """Liveness probe: returns 200 if the server process is responsive."""
    return {"live": True, "status": "ok"}


#: ``engine.info()`` keys that describe the deployment rather than the workload.
#: They reveal filesystem layout and load failures, which is too much for an
#: endpoint a scraper may reach without credentials.
_SENSITIVE_INFO = {"lm_path", "model_path", "load_error"}


@app.get("/metrics", dependencies=[Depends(require_api_key)])
async def metrics(request: Request) -> Response:
    """Counters plus a realtime factor.

    JSON stays the default so the bundled playground can ``res.json()`` it;
    Prometheus scrapers that ask for OpenMetrics (or plain text) get the text
    exposition format instead.
    """
    base = {**engine.metrics(), **engine.info()}
    base["active_streams"] = _active_websockets
    core = base.get("core")
    base["queue_size"] = core.get("queued_pieces", 0) if isinstance(core, dict) else 0
    # Deployment paths and load failures belong on /health, behind the operator's
    # own access control, not on a scrape endpoint.
    public = {k: v for k, v in base.items() if k not in _SENSITIVE_INFO}

    accept = request.headers.get("accept", "")
    wants_text = "openmetrics-text" in accept or (
        "text/plain" in accept and "application/json" not in accept
    )
    if not wants_text:
        return JSONResponse(public)

    body, media_type = _render_openmetrics(public)
    return Response(content=body, media_type=media_type)


def _render_openmetrics(payload: dict[str, Any]) -> tuple[str, str]:
    """Flatten the metrics dict into the Prometheus text exposition format."""
    lines: list[str] = []

    def emit(name: str, value: Any, kind: str = "gauge") -> None:
        metric = f"quan_asr_{name}"
        if isinstance(value, bool):
            value = int(value)
        if not isinstance(value, (int, float)):
            return
        lines.append(f"# TYPE {metric} {kind}")
        lines.append(f"{metric} {value}")

    for key, value in sorted(payload.items()):
        if key in _SENSITIVE_INFO:
            continue
        if key == "core" and isinstance(value, dict):
            for core_key, core_value in sorted(value.items()):
                emit(f"core_{core_key}", core_value)
            continue
        emit(key, value)
    lines.append("# EOF")
    return "\n".join(
        lines
    ) + "\n", "application/openmetrics-text; version=1.0.0; charset=utf-8"


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    return {"object": "list", "data": [_model_payload()]}


@app.get("/v1/models/{model_id:path}")
async def get_model(model_id: str) -> dict[str, Any]:
    _check_model(model_id)
    return _model_payload()


@app.post("/v1/audio/transcriptions", dependencies=[Depends(require_api_key)])
async def transcribe(
    request: Request,
    file: UploadFile = File(..., description="The audio file to transcribe."),
    model: str = Form(default=""),
    language: str | None = Form(default=None),
    prompt: str | None = Form(default=None),
    response_format: str = Form(default="json"),
    temperature: float = Form(default=0.0),
    stream: bool = Form(default=False),
) -> Response:
    """Transcribe an audio file.

    Only OpenAI's own parameters are accepted: ``file``, ``model``,
    ``language``, ``prompt``, ``response_format``, ``temperature``,
    ``timestamp_granularities[]``, ``stream`` and ``chunking_strategy``.
    Unknown form keys are silently ignored, the way OpenAI's API tolerates
    extra fields. Internal model knobs are deployment settings, not request
    fields: negotiate them per session on ``/v1/realtime`` instead.
    ``stream=true`` switches the response to Server-Sent Events.
    """
    # The File/Form declarations have already parsed the multipart body; the
    # shared validator turns it into OpenAI-shaped errors for everything else.
    form = await request.form()
    params = parse_transcription_form(form)

    # ``stream`` may also arrive as a URL query parameter (cURL users put it
    # in the URL; GPUStack forwards the body field).
    query_stream = request.query_params.get("stream", "").strip().lower() in (
        "true",
        "1",
        "yes",
        "on",
    )

    # The typed declarations are authoritative for the fields they cover.
    params.streaming = bool(stream) or params.streaming or query_stream
    params.response_format = (
        (
            response_format
            or form.get("response_format")
            or request.query_params.get("response_format")
            or "json"
        )
        .strip()
        .lower()
    )

    effective_language = (
        language or form.get("language") or request.query_params.get("language")
    )
    if effective_language:
        try:
            params.language = normalize_language(str(effective_language))
        except ValueError:
            params.language = None

    _check_model(model or form.get("model") or request.query_params.get("model"))
    if params.response_format not in MEDIA_TYPES:
        raise APIError(
            f"'{params.response_format}' is not a valid response_format; choose "
            f"one of {', '.join(MEDIA_TYPES)}",
            param="response_format",
            code="invalid_value",
        )

    # Readiness guard: reject immediately if model is not loaded
    if not engine.is_loaded:
        if engine.load_error:
            raise APIError(
                f"Model failed to load: {engine.load_error}",
                status_code=503,
                code="model_load_error",
                error_type="server_error",
            )
        raise APIError(
            f"Model '{settings.served_model_name}' is currently loading weights. Please wait a moment and retry.",
            status_code=503,
            code="model_loading",
            error_type="server_error",
            headers={"Retry-After": "5"},
        )

    data = await _read_upload(file)

    if params.streaming:
        # The slot stays taken until the SSE generator finishes, because the
        # decoded waveform is alive for the whole stream. If building the
        # response fails, the slot is handed back here.
        inflight.acquire()
        try:
            wav = await run_in_threadpool(_decode_upload, data)
            return _streaming_response(
                wav,
                params,
                wav.size / SAMPLE_RATE,
                settings.served_model_name,
                release=inflight.release,
            )
        except BaseException:
            inflight.release()
            raise

    # Decoding is CPU-bound (ffmpeg + resample over the whole file) and used to
    # run inline here, freezing every other connection for the duration.
    async with inflight.slot():
        wav = await run_in_threadpool(_decode_upload, data)
        duration = wav.size / SAMPLE_RATE
        model_name = settings.served_model_name

        try:
            submission, offsets = await run_in_threadpool(
                engine.transcribe_job,
                wav,
                streaming=False,
                word_ts=params.wants_words,
                vad_override=_vad_override(params),
                prompt=params.prompt,
            )
        except EngineBusyError as exc:
            # The decode queue is full. Refusing fast is the point of
            # backpressure: a 503 the client can retry beats a request that
            # hangs for minutes.
            raise APIError(
                str(exc),
                status_code=503,
                code="server_busy",
                error_type="server_error",
                headers={"Retry-After": str(exc.retry_after)},
            ) from exc
        except EngineNotReady as exc:
            raise APIError(
                str(exc),
                status_code=503,
                error_type="server_error",
                headers={"Retry-After": "5"},
            ) from exc

        try:
            segments = await run_in_threadpool(
                engine.finish_transcribe,
                submission,
                wav,
                offsets,
            )
        except asyncio.CancelledError:
            # The client went away: drop the queued pieces instead of decoding
            # them for a response nobody will read.
            submission.cancel()
            raise
        except EngineBusyError as exc:
            raise APIError(
                str(exc),
                status_code=503,
                code="server_busy",
                error_type="server_error",
                headers={"Retry-After": str(exc.retry_after)},
            ) from exc

    segments = _shape_segments(segments, params)
    body = render(
        params.response_format,
        segments,
        language=_language_of(params),
        duration=duration,
        model=model_name,
        diarize=settings.diarization_enabled,
    )
    media_type = MEDIA_TYPES[params.response_format]
    if params.response_format in ("text", "srt", "vtt"):
        return PlainTextResponse(body, media_type=media_type)
    return Response(content=body, media_type=media_type)


def _vad_override(params: TranscriptionParams) -> VadConfig | None:
    """The per-request VAD from ``chunking_strategy``, or ``None`` for auto.

    ``"auto"`` (or an omitted field) runs the Stage 1 adaptive pipeline with
    the deployment's settings. A ``server_vad`` object becomes a fresh
    :class:`VadConfig` for this request only: the engine borrows the pooled
    stateful VAD session and never mutates the global settings, so two
    concurrent requests with different strategies stay isolated.
    """
    strategy = params.chunking_strategy
    if strategy is None or strategy.is_auto:
        return None
    base = settings.vad
    return replace(
        base,
        threshold=(
            strategy.threshold if strategy.threshold is not None else base.threshold
        ),
        speech_pad_ms=(
            strategy.prefix_padding_ms
            if strategy.prefix_padding_ms is not None
            else base.speech_pad_ms
        ),
        min_silence_ms=(
            strategy.silence_duration_ms
            if strategy.silence_duration_ms is not None
            else base.min_silence_ms
        ),
    )


def _event_payload(event: StreamEvent) -> dict[str, Any]:
    """Map the engine's event kinds onto the wire event type names.

    The mapping has to be applied *after* the spread: ``as_dict`` also carries a
    ``type`` key, derived from the engine's internal kind, and spreading it last
    would overwrite the name the client is meant to see.
    """
    kind_to_type = {
        "partial": "transcript.text.delta",
        "final": "transcript.text.segment",
        "done": "transcript.text.done",
    }
    payload = event.as_dict()
    payload["type"] = kind_to_type.get(event.kind, event.kind)
    # Compatibility fields for GPUStack UI & standard OpenAI streaming clients:
    payload["delta"] = event.text
    payload["choices"] = [{"delta": {"content": event.text}, "index": 0}]
    return payload


def _streaming_response(
    wav: np.ndarray,
    params: TranscriptionParams,
    duration: float,
    model_name: str,
    release: Callable[[], None] | None = None,
) -> Response:
    """Build the Server-Sent Events response for ``stream=true``.

    ``release`` is called exactly once when the stream ends, disconnects or
    fails, so the admission-control slot taken by the caller is not leaked.
    """

    async def events() -> AsyncIterator[str]:
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        stop = threading.Event()

        # The session event goes out first, so a client that only reads the
        # head of the stream still learns the decode geometry.
        yield _sse(
            {
                "type": "transcript.text.session",
                "model": model_name,
                "language": _language_of(params),
                "sample_rate": SAMPLE_RATE,
                "step_seconds": settings.stream_step_seconds,
            }
        )

        def produce() -> None:
            def emit(payload: dict[str, Any] | None) -> None:
                if stop.is_set():
                    return
                asyncio.run_coroutine_threadsafe(queue.put(payload), loop).result()

            try:
                for event in engine.iter_stream(wav):
                    if stop.is_set():
                        break
                    emit(_event_payload(event))
            except Exception as exc:
                logger.exception("streaming decode failed")
                emit({"type": "error", "error": {"message": str(exc)}})
            finally:
                emit(None)

        worker = loop.run_in_executor(None, produce)
        finals: list[str] = []
        try:
            while True:
                payload = await queue.get()
                if payload is None:
                    break
                if payload.get("type") == "transcript.text.segment":
                    finals.append(payload["text"])
                yield _sse(payload)
        except asyncio.CancelledError:
            # The client went away: stop decoding instead of running to the end
            # of the file for a response nobody will read.
            stop.set()
            raise
        finally:
            stop.set()
            await worker
            if release is not None:
                release()

        # A final summary event carrying the whole transcript, so a client that
        # only looks at the last event still gets the text.
        full_transcript = " ".join(t for t in finals if t).strip()

        done_event: dict[str, Any] = {
            "type": "transcript.text.done",
            "text": full_transcript,
            "delta": "",
            "choices": [
                {"delta": {"content": ""}, "finish_reason": "stop", "index": 0}
            ],
            "duration": round(duration, 3),
            "model": model_name,
            "language": _language_of(params),
            "elapsed": round(time.perf_counter() - started, 3),
        }
        yield _sse(done_event)
        # Standard OpenAI stream termination marker required by GPUStack & client parsers
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            # Ask nginx and friends not to buffer, which would defeat streaming.
            "X-Accel-Buffering": "no",
            "Transfer-Encoding": "chunked",
        },
    )


# --------------------------------------------------------------------------- #
# websocket
# --------------------------------------------------------------------------- #


@app.websocket("/v1/audio/transcriptions/stream")
async def transcribe_stream(websocket: WebSocket) -> None:
    """Deprecated raw-binary live shim; negotiate config on ``/v1/realtime``.

    The client sends binary audio frames and optional text control messages
    (``stop``, ``flush`` or ``eof`` to finish; ``ping``). Each binary frame goes
    to the streaming decoder, and every event it produces is returned as JSON.

    This route carries no custom knobs: the only query parameters are ``format``
    (``f32`` default, or ``pcm16``) and ``api_key``. Everything configurable —
    turn detection, audio format, language — is negotiated per session on
    ``/v1/realtime`` instead.
    """
    logger.warning(
        "/v1/audio/transcriptions/stream is deprecated; use /v1/realtime for "
        "live transcription with session negotiation"
    )
    await websocket.accept()
    logger.info("ws session open: %s", websocket.url.path)

    if not engine.is_loaded:
        msg = (
            f"Model failed to load: {engine.load_error}"
            if engine.load_error
            else f"Model '{settings.served_model_name}' is currently loading weights. Please retry shortly."
        )
        await websocket.send_json(
            {
                "type": "error",
                "error": {
                    "message": msg,
                    "type": "server_error",
                    "code": "model_loading"
                    if not engine.load_error
                    else "model_load_error",
                },
            }
        )
        await websocket.close(code=1013)
        return

    if settings.api_key:
        header = websocket.headers.get("authorization", "")
        token = header[7:].strip() if header.lower().startswith("bearer ") else ""
        token = token or websocket.query_params.get("api_key", "")
        if not _token_matches(token):
            await websocket.send_json(
                {
                    "type": "error",
                    "error": {
                        "message": "invalid API key",
                        "type": "authentication_error",
                    },
                }
            )
            await websocket.close(code=4401)
            return

    sample_format = (websocket.query_params.get("format") or "f32").lower()
    if sample_format not in {"f32", "pcm16"}:
        await websocket.send_json(
            {
                "type": "error",
                "error": {
                    "message": "format must be 'f32' (default) or 'pcm16'",
                    "type": "invalid_request_error",
                },
            }
        )
        await websocket.close(code=4400)
        return

    try:
        live = await run_in_threadpool(engine.new_live_session)
    except EngineNotReady as exc:
        await websocket.send_json(
            {"type": "error", "error": {"message": str(exc), "type": "server_error"}}
        )
        await websocket.close(code=1011)
        return

    # Admission cap: refuse over MAX_WS_SESSIONS (and anything arriving while
    # shutting down) before session.created, so a burst of microphones cannot
    # pile up undecoded audio. The lock makes the check-and-increment atomic.
    global _active_websockets
    with _ws_admission_lock:
        over_cap = _shutting_down or (
            settings.max_ws_sessions > 0
            and _active_websockets >= settings.max_ws_sessions
        )
        if not over_cap:
            _active_websockets += 1
    if over_cap:
        reason = (
            "the server is shutting down"
            if _shutting_down
            else f"too many live streams (limit {settings.max_ws_sessions})"
        )
        await websocket.send_json(
            {
                "type": "error",
                "error": {
                    "message": reason,
                    "type": "server_error",
                    "code": "server_busy",
                },
            }
        )
        await websocket.close(code=1013)
        return

    await websocket.send_json(
        {
            "type": "session.created",
            "model": settings.served_model_name,
            "format": sample_format,
            "sample_rate": SAMPLE_RATE,
        }
    )
    _live_sockets.add(websocket)

    bytes_per_sample = 4 if sample_format == "f32" else 2
    max_bytes = int(settings.max_stream_seconds * SAMPLE_RATE * bytes_per_sample)
    received = 0
    #: Leftover bytes from a frame that did not end on a sample boundary. A
    #: chunked sender can split a sample across two frames, so the remainder is
    #: carried into the next frame instead of being dropped or crashing the
    #: buffer cast. pcm16 samples are 2 bytes, f32 samples are 4.
    carry = b""
    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            text = message.get("text")
            if text is not None:
                command = text.strip().lower()
                if command in {"stop", "flush", "eof"}:
                    final = await run_in_threadpool(live.flush)
                    if final:
                        done_payload: dict[str, Any] = {
                            "type": "transcript.text.done",
                            "text": final,
                            "final": True,
                            "end": round(live.consumed_seconds, 3),
                        }
                        await websocket.send_json(done_payload)
                    break
                if command == "ping":
                    await websocket.send_json({"type": "pong"})
                    continue
                await websocket.send_json(
                    {
                        "type": "error",
                        "error": {
                            "message": f"unknown control message: {text!r}",
                            "type": "invalid_request_error",
                        },
                    }
                )
                continue

            payload = message.get("bytes")
            if not payload:
                continue

            received += len(payload)
            if received > max_bytes:
                await websocket.send_json(
                    {
                        "type": "error",
                        "error": {
                            "message": (
                                "stream exceeded "
                                f"{settings.max_stream_seconds:.0f}s of audio"
                            ),
                            "type": "invalid_request_error",
                        },
                    }
                )
                break

            raw = carry + payload
            usable = len(raw) - (len(raw) % bytes_per_sample)
            carry = raw[usable:]
            if usable == 0:
                continue
            if sample_format == "pcm16":
                samples = np.frombuffer(raw[:usable], dtype="<i2").astype(np.float32)
                samples /= 32768.0
            else:
                samples = np.frombuffer(raw[:usable], dtype="<f4").astype(np.float32)

            try:
                events = await run_in_threadpool(live.accept, samples)
            except EngineBusyError:
                # The engine shed this step. LiveStream kept the audio, so the
                # next frame retries it; tell the client it was throttled rather
                # than dropping a chunk of speech silently.
                await websocket.send_json(
                    {
                        "type": "error",
                        "error": {
                            "message": "the server is busy; audio was buffered, "
                            "slow the stream down",
                            "type": "server_error",
                            "code": "server_busy",
                        },
                    }
                )
                continue
            for event in events:
                await websocket.send_json(_event_payload(event))

        await websocket.send_json({"type": "session.closed"})
    except Exception:
        logger.debug("websocket session ended early", exc_info=True)
    finally:
        _live_sockets.discard(websocket)
        with _ws_admission_lock:
            _active_websockets = max(0, _active_websockets - 1)
        await run_in_threadpool(live.close)
        with contextlib.suppress(RuntimeError):
            await websocket.close()


def _realtime_samples(audio_b64: str, encoding: str, input_sr: int) -> np.ndarray:
    """Decode one ``input_audio_buffer.append`` payload to float32 at 16 kHz.

    The audio is base64-encoded in the session's ``input_audio_format``:
    ``pcm16`` (little-endian signed 16-bit), ``g711_ulaw`` or ``g711_alaw``
    (8 kHz telephony companding). When the client declares a sample rate other
    than the model's 16 kHz, resample so the decoder hears the right pitch.
    Empty or undecodable input yields an empty array, never an error.
    """
    if not audio_b64:
        return np.zeros(0, dtype=np.float32)
    try:
        raw = base64.b64decode(audio_b64, validate=True)
    except (ValueError, TypeError):
        return np.zeros(0, dtype=np.float32)
    if not raw:
        return np.zeros(0, dtype=np.float32)
    if encoding == "pcm16":
        usable = len(raw) - (len(raw) % 2)
        samples = np.frombuffer(raw[:usable], dtype="<i2").astype(np.float32) / 32768.0
    else:
        samples = decode_g711(raw, encoding)
    if input_sr != SAMPLE_RATE:
        samples = to_16k_mono(samples, input_sr)
    return samples


def _realtime_raw_samples(payload: bytes, encoding: str, input_sr: int) -> np.ndarray:
    """Decode a raw binary WebSocket frame in the session's audio encoding."""
    if not payload:
        return np.zeros(0, dtype=np.float32)
    if encoding == "pcm16":
        usable = len(payload) - (len(payload) % 2)
        samples = np.frombuffer(payload[:usable], dtype="<i2").astype(np.float32)
        samples /= 32768.0
    else:
        samples = decode_g711(payload, encoding)
    if input_sr != SAMPLE_RATE:
        samples = to_16k_mono(samples, input_sr)
    return samples


def _session_vad_config(config: RealtimeSessionConfig) -> VadConfig | None:
    """The negotiated turn detection as a per-session :class:`VadConfig`.

    Built from the session's resolved settings on top of the deployment's VAD
    defaults, so two sessions negotiating different thresholds never share a
    config object and neither touches the global ``settings``.
    """
    if config.turn_detection is None:
        return None
    detection = config.turn_detection
    base = settings.vad
    return replace(
        base,
        threshold=detection.threshold,
        speech_pad_ms=detection.prefix_padding_ms,
        min_silence_ms=detection.silence_duration_ms,
    )


def _incremental_delta(sent: str, text: str) -> str:
    """The part of ``text`` that extends the already-sent prefix ``sent``.

    Realtime partials are cumulative: every event carries the whole utterance
    so far. Clients concatenate deltas, so each delta must carry only the new
    suffix, or the transcript duplicates. When a partial revises the prefix
    instead of extending it (rare: a corrected decode), the whole text goes out
    again so the client's view stays correct.
    """
    if not sent:
        return text
    if text.startswith(sent):
        return text[len(sent) :]
    return text


@app.websocket("/v1/realtime")
async def realtime(websocket: WebSocket) -> None:
    """OpenAI Realtime transcription endpoint with two-way config negotiation.

    On connect the server emits ``session.created`` with the full effective
    config. The client may send ``session.update`` (or ``transcription_session.
    update``, flat or nested ``session.audio.input.*`` shape) at any time to
    negotiate ``input_audio_format``, ``input_audio_transcription`` and
    ``turn_detection``; the server applies the change to this connection only
    and answers ``session.updated`` with the resolved config. Invalid updates
    emit an ``error`` event without closing the socket.

    Audio flows through ``input_audio_buffer.append`` (base64, or raw binary
    frames), decoded and resampled off the event loop. ``input_audio_buffer.
    commit`` ends the current utterance and keeps the session open for the next
    turn; ``input_audio_buffer.clear`` discards buffered audio and resets the
    decode window. Every utterance carries one consistent ``item_id`` across
    ``speech_started``, ``speech_stopped``, ``committed``, the transcription
    deltas and ``completed``. The transcript is the model's native output,
    unchanged.
    """
    await websocket.accept()
    logger.info("ws session open: %s", websocket.url.path)

    if not engine.is_loaded:
        msg = (
            f"Model failed to load: {engine.load_error}"
            if engine.load_error
            else f"Model '{settings.served_model_name}' is loading. Please retry."
        )
        await websocket.send_json(
            {"type": "error", "error": {"message": msg, "type": "server_error"}}
        )
        await websocket.close(code=1013)
        return

    if settings.api_key:
        header = websocket.headers.get("authorization", "")
        token = header[7:].strip() if header.lower().startswith("bearer ") else ""
        token = token or websocket.query_params.get("api_key", "")
        if not _token_matches(token):
            await websocket.send_json(
                {
                    "type": "error",
                    "error": {
                        "message": "invalid API key",
                        "type": "authentication_error",
                    },
                }
            )
            await websocket.close(code=4401)
            return

    global _active_websockets
    with _ws_admission_lock:
        over_cap = _shutting_down or (
            settings.max_ws_sessions > 0
            and _active_websockets >= settings.max_ws_sessions
        )
        if not over_cap:
            _active_websockets += 1
    if over_cap:
        await websocket.send_json(
            {
                "type": "error",
                "error": {
                    "message": "too many live streams",
                    "type": "server_error",
                    "code": "server_busy",
                },
            }
        )
        await websocket.close(code=1013)
        return

    config = RealtimeSessionConfig(
        session_id=f"sess_{secrets.token_hex(8)}",
        model=settings.served_model_name,
    )
    try:
        live = await run_in_threadpool(
            engine.new_live_session,
            None,
            None,
            None,
            None,
            None,
            vad_config=_session_vad_config(config),
            manual_commit=config.turn_detection is None,
        )
    except EngineNotReady as exc:
        await websocket.send_json(
            {"type": "error", "error": {"message": str(exc), "type": "server_error"}}
        )
        await websocket.close(code=1011)
        return

    _live_sockets.add(websocket)
    #: Per-utterance realtime state: whether speech has latched, the one
    #: ``item_id`` every event of this utterance carries, and the partial text
    #: already sent as deltas (so each delta carries only the new suffix).
    state = {"started": False, "item_id": None, "delta_sent": ""}

    async def emit(payload: dict[str, Any]) -> None:
        await websocket.send_json(payload)

    async def feed(samples: np.ndarray) -> None:
        """Run one audio block and map its events onto the realtime protocol."""
        if samples.size == 0:
            return
        try:
            events = await run_in_threadpool(live.accept, samples)
        except EngineBusyError:
            await emit(
                {
                    "type": "error",
                    "error": {
                        "message": "the server is busy; audio was buffered",
                        "type": "server_error",
                        "code": "server_busy",
                    },
                }
            )
            return
        for event in events:
            if event.kind == "partial":
                if not state["started"]:
                    state["started"] = True
                    state["item_id"] = f"item_{secrets.token_hex(6)}"
                    state["delta_sent"] = ""
                    await emit(
                        {
                            "type": "input_audio_buffer.speech_started",
                            "audio_start_ms": round(event.start * 1000),
                            "item_id": state["item_id"],
                        }
                    )
                delta = _incremental_delta(state["delta_sent"], event.text)
                state["delta_sent"] = event.text
                if delta:
                    await emit(
                        {
                            "type": "conversation.item.input_audio_transcription.delta",
                            "item_id": state["item_id"],
                            "delta": delta,
                        }
                    )
            elif event.kind == "final":
                item_id = state["item_id"] or f"item_{secrets.token_hex(6)}"
                if state["started"]:
                    state["started"] = False
                    await emit(
                        {
                            "type": "input_audio_buffer.speech_stopped",
                            "audio_end_ms": round(event.end * 1000),
                            "item_id": item_id,
                        }
                    )
                await emit(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": item_id,
                        "transcript": event.text,
                    }
                )
                # The utterance is done: drop its item so the next one starts
                # fresh and clients never merge two utterances into one item.
                state["item_id"] = None
                state["delta_sent"] = ""

    await emit({"type": "session.created", "session": config.session_payload()})

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            text = message.get("text")
            if text is not None:
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    await emit(
                        {
                            "type": "error",
                            "error": {
                                "message": "invalid JSON event",
                                "type": "invalid_request_error",
                            },
                        }
                    )
                    continue
                mtype = msg.get("type", "")
                if mtype in ("session.update", "transcription_session.update"):
                    try:
                        config = parse_session_update(msg.get("session") or {}, config)
                    except APIError as exc:
                        # Invalid negotiation: tell the client, keep the socket
                        # and the previous config intact.
                        await emit(
                            {
                                "type": "error",
                                "error": {
                                    "type": "invalid_request_error",
                                    "code": exc.code or "invalid_value",
                                    "param": exc.param,
                                    "message": exc.message,
                                },
                            }
                        )
                        continue
                    await run_in_threadpool(
                        live.update_config,
                        threshold=(
                            config.turn_detection.threshold
                            if config.turn_detection
                            else None
                        ),
                        prefix_padding_ms=(
                            config.turn_detection.prefix_padding_ms
                            if config.turn_detection
                            else None
                        ),
                        silence_duration_ms=(
                            config.turn_detection.silence_duration_ms
                            if config.turn_detection
                            else None
                        ),
                        manual_commit=config.turn_detection is None,
                    )
                    await emit(
                        {
                            "type": "session.updated",
                            "session": config.session_payload(),
                        }
                    )
                elif mtype == "input_audio_buffer.append":
                    samples = await run_in_threadpool(
                        _realtime_samples,
                        msg.get("audio", ""),
                        config.audio_encoding,
                        config.sample_rate,
                    )
                    await feed(samples)
                elif mtype == "input_audio_buffer.commit":
                    final = await run_in_threadpool(live.commit)
                    item_id = state["item_id"] or f"item_{secrets.token_hex(6)}"
                    state["started"] = False
                    await emit(
                        {"type": "input_audio_buffer.committed", "item_id": item_id}
                    )
                    await emit(
                        {
                            "type": "conversation.item.input_audio_transcription.completed",
                            "item_id": item_id,
                            "transcript": final,
                        }
                    )
                    # The utterance is done: drop its item and sent-prefix so
                    # the next one starts fresh.
                    state["item_id"] = None
                    state["delta_sent"] = ""
                elif mtype == "input_audio_buffer.clear":
                    # Actually drop the buffered audio and reset the window;
                    # the next commit sees only audio appended after this.
                    await run_in_threadpool(live.clear)
                    state["started"] = False
                    state["item_id"] = None
                    state["delta_sent"] = ""
                    await emit({"type": "input_audio_buffer.cleared"})
                elif mtype in ("response.create", "response.cancel"):
                    # No-ops for a pure STT session; acknowledged so a Realtime
                    # client's control flow does not stall.
                    await emit({"type": "response.created", "response": {}})
                else:
                    await emit(
                        {
                            "type": "error",
                            "error": {
                                "message": f"unknown realtime event: {mtype!r}",
                                "type": "invalid_request_error",
                            },
                        }
                    )
                continue

            payload = message.get("bytes")
            if payload:
                samples = await run_in_threadpool(
                    _realtime_raw_samples,
                    payload,
                    config.audio_encoding,
                    config.sample_rate,
                )
                await feed(samples)

        await emit({"type": "session.closed"})
    except Exception:
        logger.debug("realtime session ended early", exc_info=True)
    finally:
        _live_sockets.discard(websocket)
        with _ws_admission_lock:
            _active_websockets = max(0, _active_websockets - 1)
        await run_in_threadpool(live.close)
        with contextlib.suppress(RuntimeError):
            await websocket.close()
