"""OpenAI-compatible request parsing.

``/v1/audio/transcriptions`` is ``multipart/form-data``, so there is no Pydantic
model to declare. These helpers read and validate that form the way OpenAI's
server does and raise errors that render into OpenAI's error envelope.

The realtime session config (:class:`RealtimeSessionConfig`) lives here too:
it is the wire shape of ``/v1/realtime``'s ``session.created`` /
``session.update`` / ``session.updated`` negotiation, parsed from the same
OpenAI payload shapes (flat and nested ``session.audio.input.*``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Any

from .config import ResponseFormat, normalize_language

#: Response formats OpenAI documents, plus ``vtt`` which some clients send.
RESPONSE_FORMATS = tuple(fmt.value for fmt in ResponseFormat)

#: Granularities OpenAI documents. Word-level timestamps are available at the
#: encoder's 40 ms frame floor, so both ``segment`` and ``word`` are accepted.
SUPPORTED_GRANULARITIES = ("segment", "word")

#: Audio encodings the realtime endpoint accepts for ``input_audio_format``.
AUDIO_FORMATS = ("pcm16", "g711_ulaw", "g711_alaw")
#: Default sample rate per encoding: PCM16 arrives at the model's 16 kHz, the
#: G.711 telephony codecs at 8 kHz.
DEFAULT_SAMPLE_RATES = {"pcm16": 16000, "g711_ulaw": 8000, "g711_alaw": 8000}

#: Bounds for the negotiated ``chunking_strategy`` server_vad fields, matching
#: the OpenAI Realtime ``turn_detection`` ranges.
MIN_THRESHOLD = 0.0
MAX_THRESHOLD = 1.0
MIN_PREFIX_PADDING_MS = 0
MAX_PREFIX_PADDING_MS = 5000
MIN_SILENCE_DURATION_MS = 50
MAX_SILENCE_DURATION_MS = 10000

#: Defaults for a realtime session that negotiated nothing: the Stage 1
#: adaptive pipeline's own values, echoed in ``session.created``.
DEFAULT_VAD_THRESHOLD = 0.5
DEFAULT_PREFIX_PADDING_MS = 300
DEFAULT_SILENCE_DURATION_MS = 800

_TRUTHY = {"1", "true", "yes", "y", "on", "t"}
_FALSY = {"0", "false", "no", "n", "off", "f", ""}


class APIError(Exception):
    """An error that renders in OpenAI's error envelope."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        code: str | None = None,
        param: str | None = None,
        error_type: str = "invalid_request_error",
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.param = param
        self.error_type = error_type
        #: Extra response headers, e.g. ``Retry-After`` on a retryable ``503``.
        self.headers = headers or {}

    def to_payload(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": self.param,
                "code": self.code,
            }
        }


def _bad(message: str, param: str) -> APIError:
    return APIError(message, param=param, code="invalid_value")


def _parse_bool(value: Any, param: str) -> bool:
    lowered = str(value).strip().lower()
    if lowered in _TRUTHY:
        return True
    if lowered in _FALSY:
        return False
    raise _bad(f"'{value}' is not a valid boolean for '{param}'", param)


def _parse_float(value: Any, param: str) -> float:
    try:
        return float(str(value))
    except (TypeError, ValueError) as exc:
        raise _bad(f"'{value}' is not a valid number for '{param}'", param) from exc


def _parse_int(value: Any, param: str) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise _bad(f"'{value}' is not a valid integer for '{param}'", param) from exc


def _getlist(form: Any, key: str) -> list[Any]:
    """Read a repeated field, tolerating a form-like object without ``getlist``."""
    if hasattr(form, "getlist"):
        return [v for v in form.getlist(key) if v is not None]
    value = form.get(key)
    return [] if value is None else [value]


@dataclass
class ChunkingStrategy:
    """One request's ``chunking_strategy``.

    ``type is None`` means ``"auto"``: the server's Stage 1 dynamic adaptive
    pipeline cuts the audio. A ``server_vad`` type carries the client's
    negotiated ``threshold``, ``prefix_padding_ms`` and ``silence_duration_ms``
    (each ``None`` when the client omitted that field, so the deployment
    default applies).
    """

    type: str | None = None
    threshold: float | None = None
    prefix_padding_ms: int | None = None
    silence_duration_ms: int | None = None

    @property
    def is_auto(self) -> bool:
        return self.type is None


def parse_chunking_strategy(value: Any) -> ChunkingStrategy | None:
    """Parse the form field into a :class:`ChunkingStrategy`, or ``None``.

    Accepts the plain string ``"auto"``, an omitted field, or a JSON-encoded
    object (``'{"type": "server_vad", "threshold": 0.5, ...}'``). Anything
    else raises an :class:`APIError` with ``param="chunking_strategy"``.
    """
    if value is None or str(value).strip() == "":
        return None
    raw = str(value).strip()
    if raw.lower() == "auto":
        return ChunkingStrategy()
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise _bad(
            'chunking_strategy must be "auto" or a JSON object with '
            '"type": "server_vad"',
            "chunking_strategy",
        ) from exc
    if isinstance(decoded, str):
        if decoded.strip().lower() == "auto":
            return ChunkingStrategy()
        raise _bad(
            f"'{decoded}' is not a valid chunking_strategy; use \"auto\" or a "
            "server_vad object",
            "chunking_strategy",
        )
    if not isinstance(decoded, dict):
        raise _bad("chunking_strategy must be a JSON object", "chunking_strategy")
    return _parse_server_vad(decoded, "chunking_strategy")


def _parse_server_vad(obj: dict[str, Any], param: str) -> ChunkingStrategy:
    """Validate one server_vad object into a :class:`ChunkingStrategy`."""
    vad_type = obj.get("type")
    if vad_type is not None and str(vad_type) != "server_vad":
        raise _bad(
            f"'{vad_type}' is not a valid chunking_strategy type; "
            'only "server_vad" is supported',
            param,
        )
    strategy = ChunkingStrategy(type="server_vad")
    if obj.get("threshold") is not None:
        threshold = _parse_float(obj["threshold"], f"{param}.threshold")
        if not MIN_THRESHOLD <= threshold <= MAX_THRESHOLD:
            raise _bad(
                f"threshold must be between {MIN_THRESHOLD} and {MAX_THRESHOLD}",
                f"{param}.threshold",
            )
        strategy.threshold = threshold
    if obj.get("prefix_padding_ms") is not None:
        padding = _parse_int(obj["prefix_padding_ms"], f"{param}.prefix_padding_ms")
        if not MIN_PREFIX_PADDING_MS <= padding <= MAX_PREFIX_PADDING_MS:
            raise _bad(
                "prefix_padding_ms must be between "
                f"{MIN_PREFIX_PADDING_MS} and {MAX_PREFIX_PADDING_MS}",
                f"{param}.prefix_padding_ms",
            )
        strategy.prefix_padding_ms = padding
    if obj.get("silence_duration_ms") is not None:
        silence = _parse_int(obj["silence_duration_ms"], f"{param}.silence_duration_ms")
        if not MIN_SILENCE_DURATION_MS <= silence <= MAX_SILENCE_DURATION_MS:
            raise _bad(
                "silence_duration_ms must be between "
                f"{MIN_SILENCE_DURATION_MS} and {MAX_SILENCE_DURATION_MS}",
                f"{param}.silence_duration_ms",
            )
        strategy.silence_duration_ms = silence
    return strategy


@dataclass
class TranscriptionParams:
    """Validated parameters of one transcription request.

    Only OpenAI's own fields live here. Unknown form keys are ignored by
    design (OpenAI tolerates extra fields), and internal model knobs
    (``left_chunks``, ``use_lm``, ``beam_width``, ``chunk_seconds``) are never
    parsed: they are deployment settings, negotiated per session on
    ``/v1/realtime`` instead.
    """

    filename: str
    language: str | None = None
    prompt: str | None = None
    response_format: str = "json"
    temperature: float = 0.0
    streaming: bool = False
    timestamp_granularities: list[str] = field(default_factory=list)
    #: ``None`` means "auto": the Stage 1 adaptive pipeline.
    chunking_strategy: ChunkingStrategy | None = None

    @property
    def wants_timestamps(self) -> bool:
        return bool(self.timestamp_granularities)

    @property
    def wants_words(self) -> bool:
        return "word" in self.timestamp_granularities


def parse_transcription_form(form: Any) -> TranscriptionParams:
    """Turn a parsed multipart form into validated transcription params.

    ``form`` only needs ``get`` (ideally also ``getlist``), so tests can pass a
    plain mapping.
    """
    upload = form.get("file")
    filename = getattr(upload, "filename", None) or "audio"

    language: str | None = None
    raw_language = form.get("language")
    if raw_language not in (None, ""):
        try:
            language = normalize_language(raw_language)
        except ValueError as exc:
            raise APIError(
                str(exc), param="language", code="unsupported_language"
            ) from exc

    response_format = str(form.get("response_format") or "json").strip().lower()
    if not response_format:
        response_format = "json"
    if response_format not in RESPONSE_FORMATS:
        raise _bad(
            f"'{response_format}' is not a valid response_format; choose one of "
            f"{', '.join(RESPONSE_FORMATS)}",
            "response_format",
        )

    temperature = 0.0
    raw_temperature = form.get("temperature")
    if raw_temperature not in (None, ""):
        temperature = _parse_float(raw_temperature, "temperature")
        if not 0.0 <= temperature <= 1.0:
            raise _bad("temperature must be between 0 and 1", "temperature")

    granularities: list[str] = []
    for value in _getlist(form, "timestamp_granularities[]") + _getlist(
        form, "timestamp_granularities"
    ):
        normalized = str(value).strip().lower()
        if not normalized:
            continue
        if normalized not in SUPPORTED_GRANULARITIES:
            raise _bad(
                "timestamp_granularities must be a subset of "
                f"{SUPPORTED_GRANULARITIES}",
                "timestamp_granularities[]",
            )
        if normalized not in granularities:
            granularities.append(normalized)

    if granularities and response_format not in ("verbose_json", "srt", "vtt"):
        raise _bad(
            "timestamp granularities require response_format=verbose_json, srt or vtt",
            "timestamp_granularities[]",
        )

    stream_val = form.get("stream")
    streaming = (
        _parse_bool(stream_val, "stream") if stream_val not in (None, "") else False
    )

    chunking = parse_chunking_strategy(form.get("chunking_strategy"))

    prompt = form.get("prompt")
    return TranscriptionParams(
        filename=filename,
        language=language,
        prompt=str(prompt) if prompt else None,
        response_format=response_format,
        temperature=temperature,
        streaming=streaming,
        timestamp_granularities=granularities,
        chunking_strategy=chunking,
    )


# --------------------------------------------------------------------------- #
# /v1/realtime session negotiation
# --------------------------------------------------------------------------- #

#: Sentinel for "the client did not send this field", distinct from an explicit
#: ``null`` (which means "turn detection off" for ``turn_detection``).
_ABSENT = object()


@dataclass
class TurnDetection:
    """The resolved ``turn_detection`` of one realtime session."""

    threshold: float = DEFAULT_VAD_THRESHOLD
    prefix_padding_ms: int = DEFAULT_PREFIX_PADDING_MS
    silence_duration_ms: int = DEFAULT_SILENCE_DURATION_MS
    #: ``True`` when the client never pinned this field: the Stage 1 adaptive
    #: pipeline owns it. ``False`` once the client set it explicitly.
    adaptive_threshold: bool = True
    adaptive_padding: bool = True
    adaptive_silence: bool = True

    def payload(self) -> dict[str, Any]:
        return {
            "type": "server_vad",
            "threshold": self.threshold,
            "prefix_padding_ms": self.prefix_padding_ms,
            "silence_duration_ms": self.silence_duration_ms,
        }


@dataclass
class RealtimeSessionConfig:
    """One WebSocket connection's negotiated config, fully isolated.

    Built at ``session.created`` and replaced (never mutated in place) by
    :func:`parse_session_update`, so two concurrent sessions negotiating
    different configs cannot see each other's values, and nothing here is ever
    written back to the server's global ``Settings``.
    """

    session_id: str
    model: str
    language: str = "vi"
    audio_encoding: str = "pcm16"
    sample_rate: int = 16000
    #: ``None`` means manual turn mode (the client sent ``turn_detection:
    #: null``): only ``input_audio_buffer.commit`` ends an utterance.
    turn_detection: TurnDetection | None = field(default_factory=TurnDetection)
    #: ``input_audio_transcription.model``; defaults to the served model name.
    transcription_model: str | None = None

    def session_payload(self) -> dict[str, Any]:
        """The full effective config, for ``session.created``/``session.updated``."""
        return {
            "id": self.session_id,
            "object": "realtime.transcription_session",
            "model": self.model,
            "modalities": ["text"],
            "input_audio_format": self.audio_encoding,
            "input_audio_sample_rate": self.sample_rate,
            "input_audio_transcription": {
                "model": self.transcription_model or self.model,
                "language": self.language,
            },
            "turn_detection": (
                self.turn_detection.payload()
                if self.turn_detection is not None
                else None
            ),
        }


def _nested_get(session: dict[str, Any], *path: str) -> Any:
    node: Any = session
    for key in path:
        if not isinstance(node, dict):
            return _ABSENT
        node = node.get(key, _ABSENT)
    return node


def _format_encoding(value: Any, param: str) -> str:
    """Resolve an ``input_audio_format`` string or dict onto a known encoding."""
    if isinstance(value, str):
        encoding = value.strip().lower()
    elif isinstance(value, dict):
        encoding = (
            str(value.get("encoding") or value.get("format") or value.get("type") or "")
            .strip()
            .lower()
        )
        if encoding == "audio/pcm":
            encoding = "pcm16"
    else:
        raise _bad(f"'{value}' is not a valid input_audio_format", param)
    if encoding not in AUDIO_FORMATS:
        raise _bad(
            f"'{encoding}' is not a supported input_audio_format; choose one of "
            f"{', '.join(AUDIO_FORMATS)}",
            param,
        )
    return encoding


def parse_session_update(
    session: dict[str, Any], current: RealtimeSessionConfig
) -> RealtimeSessionConfig:
    """Apply one ``session.update`` payload onto a copy of ``current``.

    Accepts both OpenAI Realtime payload shapes transparently: the classic
    flat shape (``session.input_audio_format``,
    ``session.input_audio_transcription``, ``session.turn_detection``) and the
    nested GA shape (``session.audio.input.format``,
    ``session.audio.input.transcription``, ``session.audio.input.turn_detection``).
    Invalid fields raise :class:`APIError` so the route can emit an ``error``
    event without dropping the socket.
    """
    if not isinstance(session, dict):
        raise _bad("session.update requires a session object", "session")
    audio_input = _nested_get(session, "audio", "input")
    if not isinstance(audio_input, dict):
        audio_input = {}

    updated = current
    fmt = session.get("input_audio_format", _ABSENT)
    if fmt is _ABSENT:
        fmt = audio_input.get("format", _ABSENT)
    if fmt is not _ABSENT:
        encoding = _format_encoding(fmt, "input_audio_format")
        sample_rate = _ABSENT
        if isinstance(fmt, dict) and fmt.get("sample_rate") is not None:
            sample_rate = fmt["sample_rate"]
        if session.get("input_audio_sample_rate") is not None:
            sample_rate = session["input_audio_sample_rate"]
        if audio_input.get("sample_rate") is not None:
            sample_rate = audio_input["sample_rate"]
        rate = updated.sample_rate
        if sample_rate is not _ABSENT:
            rate = _parse_int(sample_rate, "input_audio_sample_rate")
            if rate <= 0:
                raise _bad(
                    "input_audio_sample_rate must be a positive integer",
                    "input_audio_sample_rate",
                )
        else:
            rate = DEFAULT_SAMPLE_RATES[encoding]
        updated = _replace(updated, audio_encoding=encoding, sample_rate=rate)

    transcription = session.get("input_audio_transcription", _ABSENT)
    if transcription is _ABSENT:
        transcription = audio_input.get("transcription", _ABSENT)
    if transcription is not _ABSENT and transcription is not None:
        if not isinstance(transcription, dict):
            raise _bad(
                "input_audio_transcription must be an object",
                "input_audio_transcription",
            )
        language = transcription.get("language")
        if language not in (None, ""):
            try:
                updated = _replace(updated, language=normalize_language(str(language)))
            except ValueError as exc:
                raise APIError(
                    str(exc),
                    param="input_audio_transcription.language",
                    code="invalid_value",
                ) from exc
        model = transcription.get("model")
        if model not in (None, ""):
            updated = _replace(updated, transcription_model=str(model))

    turn = session.get("turn_detection", _ABSENT)
    if turn is _ABSENT:
        turn = audio_input.get("turn_detection", _ABSENT)
    if turn is not _ABSENT:
        updated = _replace(updated, turn_detection=_parse_turn_detection(turn))

    return updated


def _replace(config: RealtimeSessionConfig, **changes: Any) -> RealtimeSessionConfig:
    return replace(config, **changes)


def _parse_turn_detection(value: Any) -> TurnDetection | None:
    """Validate one ``turn_detection`` value: ``null`` or a server_vad object."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise _bad("turn_detection must be an object or null", "turn_detection")
    vad_type = value.get("type", "server_vad")
    if str(vad_type) != "server_vad":
        raise _bad(
            f"'{vad_type}' is not a valid turn_detection type; only "
            '"server_vad" is supported',
            "turn_detection.type",
        )
    detection = TurnDetection()
    if value.get("threshold") is not None:
        threshold = _parse_float(value["threshold"], "turn_detection.threshold")
        if not MIN_THRESHOLD <= threshold <= MAX_THRESHOLD:
            raise _bad(
                f"threshold must be between {MIN_THRESHOLD} and {MAX_THRESHOLD}",
                "turn_detection.threshold",
            )
        detection.threshold = threshold
        detection.adaptive_threshold = False
    if value.get("prefix_padding_ms") is not None:
        padding = _parse_int(
            value["prefix_padding_ms"], "turn_detection.prefix_padding_ms"
        )
        if not MIN_PREFIX_PADDING_MS <= padding <= MAX_PREFIX_PADDING_MS:
            raise _bad(
                "prefix_padding_ms must be between "
                f"{MIN_PREFIX_PADDING_MS} and {MAX_PREFIX_PADDING_MS}",
                "turn_detection.prefix_padding_ms",
            )
        detection.prefix_padding_ms = padding
        detection.adaptive_padding = False
    if value.get("silence_duration_ms") is not None:
        silence = _parse_int(
            value["silence_duration_ms"], "turn_detection.silence_duration_ms"
        )
        if not MIN_SILENCE_DURATION_MS <= silence <= MAX_SILENCE_DURATION_MS:
            raise _bad(
                "silence_duration_ms must be between "
                f"{MIN_SILENCE_DURATION_MS} and {MAX_SILENCE_DURATION_MS}",
                "turn_detection.silence_duration_ms",
            )
        detection.silence_duration_ms = silence
        detection.adaptive_silence = False
    return detection
