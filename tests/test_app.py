"""Tests for the pure-Python pieces, plus the HTTP API with a stubbed engine.

The suite deliberately never imports ``torch`` or ``quan_transcribe``: the model
is replaced by a fake whose ``transcribe``/``iter_stream`` behaviour is scripted.
That keeps it fast and runnable on a laptop, and it still covers the parts most
likely to break: parameter validation, response rendering, error envelopes, the
SSE framing and the WebSocket protocol.
"""

from __future__ import annotations

import itertools
import json
import threading
import time
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.audio import SAMPLE_RATE, Segment, split_with_offsets, to_16k_mono
from app.config import Settings
from app.engine import StreamEvent
from app.formats import merge_segments_by_sentence, render, to_srt, to_vtt
from app.schemas import APIError, parse_transcription_form

# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #


def _collect_errors(errors, call, *args):
    """Wrap a callable for a test thread, recording rather than raising.

    A thread that raises prints an unhandled-exception warning, which is noisy
    and can fail the suite under ``-W error``; collecting the exception lets the
    test assert on it instead.
    """

    def run():
        try:
            call(*args)
        except BaseException as exc:
            errors.append(exc)

    return run


def test_settings_defaults():
    settings = Settings.from_env()
    assert settings.model_path
    assert settings.served_model_name == "QUAN-Transcribe-1.0"
    assert settings.port == 8000
    assert settings.preload is True
    assert settings.left_chunks is None
    assert settings.chunk_seconds == 30.0
    assert settings.stream_step_seconds == 0.48
    assert settings.cors_origins == ("*",)
    # Greedy by default: the LM adds a CPU cost and a separate download.
    assert settings.use_lm is False
    assert settings.lm_path is None
    assert settings.supports_lm is False
    assert settings.beam_width == 32
    # Unset alpha/beta deliberately defer to the LM's own lm_config.json.
    assert settings.lm_alpha is None
    assert settings.lm_beta is None
    assert settings.lm_source == "none (greedy decoding)"
    # VAD is opt-in: it adds a dependency and is only a win on real call audio.
    assert settings.use_vad is False
    assert settings.vad_speech_pad_ms == 250
    assert settings.vad_trim_silence is True


def test_settings_lm_from_env(monkeypatch):
    monkeypatch.setenv("USE_LM", "true")
    monkeypatch.setenv("BEAM_WIDTH", "8")
    monkeypatch.setenv("LM_ALPHA", "0.5")
    monkeypatch.setenv("LM_BETA", "2.0")
    settings = Settings.from_env()
    assert settings.use_lm is True
    assert settings.supports_lm is True
    assert settings.beam_width == 8
    assert settings.lm_alpha == 0.5
    assert settings.lm_beta == 2.0
    assert settings.lm_source == "bundled lm/ from the model repo"


def test_lm_path_implies_lm(monkeypatch):
    monkeypatch.setenv("LM_PATH", "/models/vi_4gram.bin")
    settings = Settings.from_env()
    # LM_PATH alone is enough: the user asked for a specific model.
    assert settings.supports_lm is True
    assert settings.lm_source == "/models/vi_4gram.bin"


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "/models/quan")
    monkeypatch.setenv("PORT", "9999")
    monkeypatch.setenv("USE_LM", "true")
    monkeypatch.setenv("LEFT_CHUNKS", "3")
    monkeypatch.setenv("PRELOAD", "false")
    monkeypatch.setenv("CORS_ORIGINS", "https://a.example, https://b.example")
    settings = Settings.from_env()
    assert settings.model_path == "/models/quan"
    assert settings.port == 9999
    assert settings.use_lm is True
    assert settings.left_chunks == 3
    assert settings.preload is False
    assert settings.cors_origins == ("https://a.example", "https://b.example")


def test_settings_merge_rejects_unknown():
    settings = Settings.from_env()
    with pytest.raises(TypeError):
        settings.merge(nonsense=1)
    assert settings.merge(port=1234).port == 1234


def test_blank_env_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("PORT", "   ")
    monkeypatch.setenv("MODEL_PATH", "")
    settings = Settings.from_env()
    assert settings.port == 8000
    assert settings.model_path


# --------------------------------------------------------------------------- #
# audio
# --------------------------------------------------------------------------- #


def test_to_16k_mono_downmixes_and_resamples():
    stereo = np.stack(
        [np.ones(32_000, dtype=np.float32), np.zeros(32_000, dtype=np.float32)], axis=1
    )
    mono = to_16k_mono(stereo, 32_000)
    assert mono.ndim == 1
    # 1 s at 32 kHz becomes 1 s at 16 kHz.
    assert abs(len(mono) - SAMPLE_RATE) <= 2
    # soxr is band-limited, so it rings where the signal steps 0 -> 0.5 -> 0.
    # Only the interior is flat; the edges are expected to overshoot.
    assert np.allclose(mono[100:-100], 0.5, atol=1e-4)
    assert np.allclose(mono, 0.5, atol=0.2)


def test_to_16k_mono_accepts_channels_first():
    stereo = np.stack([np.ones(100, dtype=np.float32)] * 2, axis=0)
    assert to_16k_mono(stereo, SAMPLE_RATE).shape == (100,)


def test_split_with_offsets_is_contiguous_and_lossless():
    wav = np.random.default_rng(0).normal(0, 0.1, 5 * SAMPLE_RATE).astype(np.float32)
    pieces = split_with_offsets(wav, chunk_s=2.0, search_s=0.5)
    assert len(pieces) >= 3
    # Offsets must be strictly increasing and cover the whole waveform.
    assert pieces[0][1] == 0
    assert pieces[-1][2] == len(wav)
    for (_, _, end), (_, start, _) in itertools.pairwise(pieces):
        assert end == start
    # No sample is invented or dropped.
    total = sum(len(p[0]) for p in pieces)
    assert total == len(wav)


def test_split_with_offsets_respects_the_chunk_length():
    wav = np.zeros(10 * SAMPLE_RATE, dtype=np.float32)
    for piece, start, end in split_with_offsets(wav, chunk_s=3.0):
        assert end - start == len(piece)
        assert len(piece) <= 3.0 * SAMPLE_RATE


def test_split_with_offsets_drops_very_short_tail():
    # 100 ms of audible audio followed by a long silence: the tail piece is
    # under MIN_PIECE_SECONDS and must be filtered out.
    wav = np.zeros(int(0.1 * SAMPLE_RATE), dtype=np.float32)
    pieces = split_with_offsets(wav, chunk_s=10.0)
    assert pieces == []


def test_split_with_offsets_in_regions_never_spans_a_gap():
    wav = np.random.default_rng(0).normal(0, 0.1, 10 * SAMPLE_RATE).astype(np.float32)
    regions = [(0, 2 * SAMPLE_RATE), (5 * SAMPLE_RATE, 6 * SAMPLE_RATE)]
    pieces = split_with_offsets(wav, chunk_s=1.0, regions=regions)
    # Every piece stays inside a single region...
    for _, start, end in pieces:
        assert any(lo <= start and end <= hi for lo, hi in regions)
    # ...and the 2 s..5 s gap is never decoded.
    assert sum(end - start for _, start, end in pieces) == 3 * SAMPLE_RATE


def test_split_with_offsets_in_regions_splits_each_region_independently():
    wav = np.random.default_rng(1).normal(0, 0.1, 6 * SAMPLE_RATE).astype(np.float32)
    pieces = split_with_offsets(wav, chunk_s=1.0, regions=[(0, SAMPLE_RATE)])
    assert len(pieces) == 1
    assert pieces[0][1] == 0
    assert pieces[0][2] == SAMPLE_RATE


# --------------------------------------------------------------------------- #
# formats
# --------------------------------------------------------------------------- #


@pytest.fixture()
def segments():
    return [
        Segment(text="xin chào", start=0.0, end=1.25),
        Segment(text="tôi tên là nam", start=1.25, end=3.5),
    ]


def test_srt(segments):
    out = to_srt(segments)
    assert out.startswith("1\n00:00:00,000 --> 00:00:01,250\nxin chào")
    assert "00:00:01,250 --> 00:00:03,500" in out
    assert out.endswith("\n")


def test_vtt(segments):
    out = to_vtt(segments)
    assert out.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:01.250" in out


def test_json_and_text(segments):
    payload = json.loads(
        render("json", segments, language="vi", duration=3.5, model="m")
    )
    assert payload == {"text": "xin chào tôi tên là nam"}
    assert (
        render("text", segments, language="vi", duration=3.5, model="m")
        == "xin chào tôi tên là nam"
    )


def test_verbose_json_shape(segments):
    payload = json.loads(
        render("verbose_json", segments, language="vi", duration=3.5, model="m")
    )
    assert payload["language"] == "vi"
    assert payload["task"] == "transcribe"
    assert payload["duration"] == 3.5
    assert payload["model"] == "m"
    assert len(payload["segments"]) == 2
    assert payload["segments"][0]["start"] == 0.0
    assert payload["segments"][1]["end"] == 3.5


def test_render_rejects_unknown_format(segments):
    with pytest.raises(ValueError):
        render("yaml", segments, language="vi", duration=1.0, model="m")


def test_timestamp_rollover():
    out = to_srt([Segment(text="x", start=3661.5, end=3662.0)])
    assert "01:01:01,500 --> 01:01:02,000" in out


def test_merge_segments_by_sentence():
    # No punctuation at the boundary and no gap => one merged segment.
    merged = merge_segments_by_sentence(
        [Segment("toi di", 0.0, 1.0), Segment("hoc moi ngay", 1.0, 2.0)]
    )
    assert len(merged) == 1
    assert merged[0].text == "toi di hoc moi ngay"
    assert merged[0].start == 0.0 and merged[0].end == 2.0

    # A sentence ending in a full stop is a real boundary.
    kept = merge_segments_by_sentence(
        [Segment("toi di hoc.", 0.0, 1.0), Segment("moi ngay", 1.0, 2.0)]
    )
    assert [s.text for s in kept] == ["toi di hoc.", "moi ngay"]

    # A long silence is a boundary even without punctuation.
    kept = merge_segments_by_sentence(
        [Segment("toi di", 0.0, 1.0), Segment("hoc", 3.0, 4.0)]
    )
    assert len(kept) == 2


# --------------------------------------------------------------------------- #
# request parsing
# --------------------------------------------------------------------------- #


class _Form(dict):
    """Minimal stand-in for Starlette's FormData."""

    def __init__(self, data, lists=None):
        super().__init__(data)
        self._lists = lists or {}

    def getlist(self, key):
        return self._lists.get(key, [])


def test_parse_minimal_form():
    params = parse_transcription_form(_Form({"file": object()}))
    assert params.response_format == "json"
    assert params.streaming is False
    assert params.language is None


def test_parse_rejects_unsupported_language():
    with pytest.raises(APIError) as excinfo:
        parse_transcription_form(_Form({"file": object(), "language": "fr"}))
    assert excinfo.value.param == "language"
    assert excinfo.value.code == "unsupported_language"


@pytest.mark.parametrize("value", ["vi", "VI", "vi-VN", "vietnamese"])
def test_parse_accepts_vietnamese_language(value):
    params = parse_transcription_form(_Form({"file": object(), "language": value}))
    assert params.language == "vi"


def test_parse_auto_language_is_none():
    params = parse_transcription_form(_Form({"file": object(), "language": "auto"}))
    assert params.language is None


@pytest.mark.parametrize(
    "field,value,param",
    [
        ("response_format", "yaml", "response_format"),
        ("temperature", "5", "temperature"),
        ("temperature", "warm", "temperature"),
        ("stream", "maybe", "stream"),
        ("chunking_strategy", "not json", "chunking_strategy"),
        ("chunking_strategy", '{"type":"client_vad"}', "chunking_strategy"),
        (
            "chunking_strategy",
            '{"type":"server_vad","threshold":1.5}',
            "chunking_strategy.threshold",
        ),
        (
            "chunking_strategy",
            '{"type":"server_vad","prefix_padding_ms":9000}',
            "chunking_strategy.prefix_padding_ms",
        ),
        (
            "chunking_strategy",
            '{"type":"server_vad","silence_duration_ms":10}',
            "chunking_strategy.silence_duration_ms",
        ),
    ],
)
def test_parse_rejects_out_of_range(field, value, param):
    with pytest.raises(APIError) as excinfo:
        parse_transcription_form(_Form({"file": object(), field: value}))
    assert excinfo.value.param == param


def test_parse_rejects_timestamps_without_timed_format():
    form = _Form(
        {"file": object(), "response_format": "json"},
        {"timestamp_granularities[]": ["segment"]},
    )
    with pytest.raises(APIError) as excinfo:
        parse_transcription_form(form)
    assert excinfo.value.param == "timestamp_granularities[]"


def test_parse_accepts_timestamps_with_verbose_json():
    form = _Form(
        {"file": object(), "response_format": "verbose_json"},
        {"timestamp_granularities[]": ["segment", "segment"]},
    )
    params = parse_transcription_form(form)
    assert params.timestamp_granularities == ["segment"]


def test_parse_ignores_unknown_custom_fields():
    # OpenAI tolerates extra form fields: legacy custom knobs must not raise
    # and must not land on the params object.
    params = parse_transcription_form(
        _Form(
            {
                "file": object(),
                "stream": "true",
                "stream_partials": "false",
                "left_chunks": "0",
                "use_lm": "true",
                "beam_width": "8",
                "chunk_seconds": "12.5",
                "diarize": "true",
                "speaker_labels": "true",
            }
        )
    )
    assert params.streaming is True
    assert not hasattr(params, "left_chunks")
    assert not hasattr(params, "use_lm")
    assert not hasattr(params, "beam_width")
    assert not hasattr(params, "chunk_seconds")
    assert not hasattr(params, "diarize")
    assert not hasattr(params, "streaming_partials")


def test_parse_chunking_strategy_auto():
    params = parse_transcription_form(
        _Form({"file": object(), "chunking_strategy": "auto"})
    )
    assert params.chunking_strategy is not None
    assert params.chunking_strategy.is_auto

    # Omitted means auto too.
    params = parse_transcription_form(_Form({"file": object()}))
    assert params.chunking_strategy is None


def test_parse_chunking_strategy_server_vad():
    params = parse_transcription_form(
        _Form(
            {
                "file": object(),
                "chunking_strategy": (
                    '{"type":"server_vad","threshold":0.65,'
                    '"prefix_padding_ms":350,"silence_duration_ms":600}'
                ),
            }
        )
    )
    strategy = params.chunking_strategy
    assert strategy is not None
    assert not strategy.is_auto
    assert strategy.type == "server_vad"
    assert strategy.threshold == 0.65
    assert strategy.prefix_padding_ms == 350
    assert strategy.silence_duration_ms == 600


def test_api_error_payload_shape():
    payload = APIError("boom", param="p", code="c", status_code=418).to_payload()
    assert payload["error"]["message"] == "boom"
    assert payload["error"]["param"] == "p"
    assert payload["error"]["code"] == "c"
    assert payload["error"]["type"] == "invalid_request_error"


# --------------------------------------------------------------------------- #
# LM selection
# --------------------------------------------------------------------------- #


class _StubDecoder:
    def __init__(self):
        self.alpha = 0.3
        self.beta = 1.0
        #: beam_width of every decode call, so tests can assert the knob flowed.
        self.calls: list[int] = []

    def decode(self, log_probs, beam_width, **kwargs):
        self.calls.append(beam_width)
        return [2]


class _StubAsr:
    """The subset of ``QuanTranscribe`` the engine touches."""

    def __init__(self, with_lm=True):
        self.device = "cpu"
        self.lm_decoder = _StubDecoder() if with_lm else None
        self.model = type("M", (), {"cfg": type("C", (), {"chunk_frames": 12})})()
        self.run_calls = []
        self.forward_calls = []

    def _run(self, wavs, streaming, left_chunks, decoder, beam_width):
        self.run_calls.append(
            {
                "decoder_is_none": decoder is None,
                "beam_width": beam_width,
                "streaming": streaming,
                "left_chunks": left_chunks,
            }
        )
        return ["" for _ in wavs]

    def _forward(self, wavs, streaming, left_chunks):
        self.forward_calls.append((len(wavs), streaming, left_chunks))
        n = len(wavs)
        return np.zeros((n, 4), dtype=np.float32), np.array([4] * n)

    def decode_units(self, ids):
        return " ".join(str(i) for i in ids)


def _engine(**overrides):
    from app.engine import TranscriptionEngine

    settings = replace(Settings.from_env(), **overrides)
    engine = TranscriptionEngine(settings)
    return engine


def test_greedy_when_no_lm_configured():
    from app.audio import Segment

    engine = _engine()
    stub = _StubAsr()
    engine._asr = stub
    engine.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
    assert stub.run_calls[-1]["decoder_is_none"] is True
    assert isinstance(Segment("", 0.0, 0.0), Segment)


def test_lm_used_when_configured():
    engine = _engine(use_lm=True)
    stub = _StubAsr(with_lm=True)
    engine._asr = stub
    engine.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
    # The LM path runs the forward on the model thread and the beam search on
    # the worker pool, so the decoder is called and _run is not.
    assert stub.lm_decoder.calls
    assert stub.run_calls == []


def test_use_lm_false_forces_greedy_even_with_lm_loaded():
    engine = _engine(use_lm=True)
    stub = _StubAsr(with_lm=True)
    engine._asr = stub
    engine.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), use_lm=False)
    assert stub.run_calls[-1]["decoder_is_none"] is True
    assert stub.lm_decoder.calls == []


def test_requesting_lm_without_one_is_an_error():
    from app.engine import EngineNotReady

    engine = _engine()
    engine._asr = _StubAsr(with_lm=False)
    with pytest.raises(EngineNotReady, match="no KenLM model is loaded"):
        engine.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), use_lm=True)


def test_per_request_beam_width_overrides_the_default():
    engine = _engine(use_lm=True, beam_width=32)
    stub = _StubAsr()
    engine._asr = stub
    engine.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), beam_width=8)
    assert stub.lm_decoder.calls[-1] == 8


def test_frame_confidences_and_leading_word_confidence():
    from app.engine import _frame_confidences, _leading_word_confidence

    # (T, V) log-probs: frames 0-1 strongly unit 1, frames 2-3 weakly unit 2.
    lp = np.array(
        [
            [-10.0, 0.0, -10.0],
            [-10.0, 0.0, -10.0],
            [-10.0, -10.0, -2.0],
            [-10.0, -10.0, -2.0],
        ],
        dtype=np.float32,
    )
    conf = _frame_confidences(lp)
    assert conf[0] == pytest.approx(1.0)  # exp(0.0)
    assert conf[2] == pytest.approx(float(np.exp(-2.0)))
    argmax = lp.argmax(-1)
    # The leading word (unit 1) is the high-confidence opening run.
    assert _leading_word_confidence(argmax, lp) == pytest.approx(1.0)


def _gate_asr(lp_rows):
    """A stub whose forward returns fixed log-probs and maps units to words."""

    class Asr:
        device = "cpu"
        lm_decoder = None
        model = type("M", (), {"cfg": type("C", (), {"chunk_frames": 12})})()

        def _forward(self, wavs, streaming, left_chunks):
            lp = np.array(lp_rows, dtype=np.float32)
            return np.stack([lp] * len(wavs)), np.array([len(lp_rows)] * len(wavs))

        def decode_units(self, ids):
            return " ".join({1: "alo", 2: "call"}.get(i, "") for i in ids).strip()

    return Asr()


def test_confidence_gated_lm_falls_back_to_greedy():
    engine = _engine(use_lm=True)
    # Leading word high-confidence, trailing word low-confidence.
    stub = _gate_asr(
        [
            [-10.0, 0.0, -10.0],
            [-10.0, 0.0, -10.0],
            [-10.0, -10.0, -2.0],
            [-10.0, -10.0, -2.0],
        ]
    )

    class Decoder:
        alpha = 0.3
        beta = 1.0

        def decode(self, log_probs, beam_width, **kwargs):
            return [2]  # beam search drops the opening word "alo"

    stub.lm_decoder = Decoder()
    engine._asr = stub
    segments = engine.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
    # The opening word is acoustically stronger than average, so the greedy
    # read wins over the beam that dropped it.
    assert segments[0].text == "alo call"


def test_confidence_gate_keeps_beam_when_leading_is_weak():
    engine = _engine(use_lm=True)
    # Leading word low-confidence, trailing word high-confidence.
    stub = _gate_asr(
        [
            [-10.0, -2.0, -10.0],
            [-10.0, -2.0, -10.0],
            [-10.0, -10.0, 0.0],
            [-10.0, -10.0, 0.0],
        ]
    )

    class Decoder:
        alpha = 0.3
        beta = 1.0

        def decode(self, log_probs, beam_width, **kwargs):
            return [2]  # beam says "call"

    stub.lm_decoder = Decoder()
    engine._asr = stub
    segments = engine.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
    # The opening word is weaker than average, so the beam result stands.
    assert segments[0].text == "call"


def test_confidence_gate_rescues_quiet_leading_word():
    engine = _engine(use_lm=True)
    # A quiet but real opening "alo" (CTC confidence ~0.37, below the old
    # 0.70 gate and below the loud "call"), which the beam drops. The absolute
    # floor rescues it so the text keeps "alo" and matches the greedy words.
    stub = _gate_asr(
        [
            [-10.0, -1.0, -10.0],
            [-10.0, -1.0, -10.0],
            [-10.0, -10.0, 0.0],
            [-10.0, -10.0, 0.0],
        ]
    )

    class Decoder:
        alpha = 0.3
        beta = 1.0

        def decode(self, log_probs, beam_width, **kwargs):
            return [2]  # beam says "call", dropping the quiet "alo"

    stub.lm_decoder = Decoder()
    engine._asr = stub
    segments = engine.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
    assert segments[0].text == "alo call"


def test_engine_reports_lm_details():
    engine = _engine(use_lm=True, beam_width=16)
    engine._asr = _StubAsr()
    info = engine.info()
    assert info["lm"] is True
    assert info["beam_width"] == 16
    assert info["lm_alpha"] == 0.3
    assert info["lm_beta"] == 1.0


# --------------------------------------------------------------------------- #
# voice activity detection
# --------------------------------------------------------------------------- #


class _StubVad:
    """A VAD whose speech regions are scripted, so no torch is needed."""

    def __init__(self, regions=None, trim_silence=True, fail=False):
        self.regions_found = list(regions or [])
        self.trim_silence = trim_silence
        self.fail = fail
        self.keep_silence_calls = []

    def regions(self, wav, *, keep_silence):
        self.keep_silence_calls.append(keep_silence)
        if self.fail:
            raise RuntimeError("vad exploded")
        if keep_silence:
            bounds = sorted({0, len(wav), *itertools.chain(*self.regions_found)})
            return list(itertools.pairwise(bounds))
        return list(self.regions_found)

    def stats(self):
        return {"enabled": True, "loaded": True, "backend": "stub"}


def test_vad_settings_from_env(monkeypatch):
    monkeypatch.setenv("USE_VAD", "true")
    monkeypatch.setenv("VAD_SPEECH_PAD_MS", "100")
    monkeypatch.setenv("VAD_MIN_SILENCE_MS", "500")
    monkeypatch.setenv("VAD_TRIM_SILENCE", "false")
    settings = Settings.from_env()
    assert settings.use_vad is True
    assert settings.vad_speech_pad_ms == 100
    assert settings.vad_min_silence_ms == 500
    assert settings.vad_trim_silence is False
    config = settings.vad
    assert config.enabled is True
    assert config.speech_pad_ms == 100
    assert config.min_silence_ms == 500
    assert config.trim_silence is False


def test_vad_zero_padding_is_preserved(monkeypatch):
    # 0 is a meaningful value: no padding at all.
    monkeypatch.setenv("VAD_SPEECH_PAD_MS", "0")
    assert Settings.from_env().vad_speech_pad_ms == 0


def test_vad_keeps_silence_tiles_the_whole_waveform():
    from app.vad import VAD, VadConfig

    detector = VAD(VadConfig(enabled=True))
    detector.speech_regions = lambda wav: [(1600, 3200), (6400, 8000)]
    regions = detector.regions(
        np.zeros(5 * SAMPLE_RATE, dtype=np.float32), keep_silence=True
    )
    # Every sample belongs to exactly one region, gaps included.
    assert regions == [
        (0, 1600),
        (1600, 3200),
        (3200, 6400),
        (6400, 8000),
        (8000, 5 * SAMPLE_RATE),
    ]


def test_vad_trim_returns_only_speech():
    from app.vad import VAD, VadConfig

    detector = VAD(VadConfig(enabled=True))
    detector.speech_regions = lambda wav: [(1600, 3200), (6400, 8000)]
    regions = detector.regions(
        np.zeros(5 * SAMPLE_RATE, dtype=np.float32), keep_silence=False
    )
    assert regions == [(1600, 3200), (6400, 8000)]


def test_engine_uses_vad_regions_when_enabled():
    engine = _engine(use_vad=True)
    engine._asr = _StubAsr()
    stub = _StubVad([(0, SAMPLE_RATE)], trim_silence=True)
    engine._vad = stub
    engine.transcribe(np.zeros(4 * SAMPLE_RATE, dtype=np.float32))
    # Trim is on by default, so silence ranges are requested, not full tiling.
    assert stub.keep_silence_calls == [False]


def test_engine_asks_vad_to_keep_silence_when_trimming_is_off():
    engine = _engine(use_vad=True, vad_trim_silence=False)
    engine._asr = _StubAsr()
    stub = _StubVad([(0, SAMPLE_RATE)], trim_silence=False)
    engine._vad = stub
    engine.transcribe(np.zeros(4 * SAMPLE_RATE, dtype=np.float32))
    assert stub.keep_silence_calls == [True]


def test_engine_ignores_vad_when_disabled():
    engine = _engine(use_vad=False)
    engine._asr = _StubAsr()
    stub = _StubVad([(0, SAMPLE_RATE)])
    engine._vad = stub
    engine.transcribe(np.zeros(2 * SAMPLE_RATE, dtype=np.float32))
    assert stub.keep_silence_calls == []


def test_engine_falls_back_when_vad_fails():
    engine = _engine(use_vad=True)
    engine._asr = _StubAsr()
    engine._vad = _StubVad([(0, 10)], fail=True)
    segments = engine.transcribe(np.zeros(2 * SAMPLE_RATE, dtype=np.float32))
    # A broken VAD must not fail the request: the whole file is decoded.
    assert len(segments) == 1
    assert segments[0].end == pytest.approx(2.0)


def test_engine_reports_vad_in_info_and_metrics():
    engine = _engine(use_vad=True)
    engine._asr = _StubAsr()
    engine._vad = _StubVad()
    assert engine.info()["vad"]["enabled"] is True
    assert engine.metrics()["vad"]["backend"] == "stub"


def test_vad_is_absent_from_metrics_when_unused():
    engine = _engine(use_vad=False)
    engine._asr = _StubAsr()
    assert engine.metrics()["vad"] is None


# --------------------------------------------------------------------------- #
# hardware profile and micro-batching
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("device", "profile"),
    [
        (None, "auto"),
        ("auto", "auto"),
        ("cpu", "cpu"),
        ("mps", "mps"),
        ("cuda", "cuda"),
        ("cuda:1", "cuda"),
        ("rocm", "cuda"),
    ],
)
def test_profile_derives_from_device(device, profile):
    assert _engine(device=device).settings.profile == profile


def test_microbatch_defaults_are_on():
    settings = Settings.from_env()
    assert settings.microbatch_seconds == 0.15
    assert settings.microbatch_max_wait_ms == 20.0
    assert settings.microbatch_max_requests == 8
    assert settings.max_queue == 256
    assert settings.max_interactive == 64
    assert settings.tf32 is True
    assert settings.cpu_threads is None


def test_microbatch_can_be_disabled_from_env(monkeypatch):
    monkeypatch.setenv("MICROBATCH_SECONDS", "0")
    assert Settings.from_env().microbatch_seconds == 0.0


def test_zero_wait_is_preserved(monkeypatch):
    """0 is a meaningful wait: batch only what is already queued."""
    monkeypatch.setenv("MICROBATCH_MAX_WAIT_MS", "0")
    assert Settings.from_env().microbatch_max_wait_ms == 0.0


def test_queue_caps_from_env(monkeypatch):
    monkeypatch.setenv("MAX_QUEUE", "0")
    monkeypatch.setenv("MAX_INTERACTIVE", "4")
    settings = Settings.from_env()
    # 0 is meaningful here too: it disables the cap rather than parsing to 0.
    assert settings.max_queue == 0
    assert settings.max_interactive == 4


# --------------------------------------------------------------------------- #
# engine core (the scheduler that owns the model)
# --------------------------------------------------------------------------- #


def _start_core(engine, **overrides):
    """Attach a scripted model to the engine and bring its core up.

    Tests drive the scheduler directly rather than the model: the run function
    is a Python callable, so the whole priority / coalescing / backpressure
    surface is exercised without torch.
    """
    settings = replace(engine.settings, **overrides)
    engine.settings = settings
    engine._asr = _StubAsr()
    engine._start_core()
    return engine._core


def test_core_coalesces_concurrent_requests():
    """Two overlapping requests should share one forward pass, not two."""
    import threading

    engine = _engine()
    core = _start_core(engine, microbatch_seconds=0.15, microbatch_max_wait_ms=50.0)
    try:
        barrier = threading.Barrier(2)

        def call():
            barrier.wait()
            engine.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))

        threads = [threading.Thread(target=call) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)

        stats = core.stats()
        assert stats["pieces_run"] == 2
        # The whole point: two requests, one launch.
        assert stats["batches_run"] == 1
    finally:
        engine.close()


def test_core_packs_by_padded_cost():
    """A long piece must not drag an unrelated short one into its batch."""
    from app.core import EngineCore

    seen: list[list[int]] = []
    core = EngineCore(
        lambda wavs, _ctx: (seen.append([len(w) for w in wavs]), ["" for _ in wavs])[1],
        sample_rate=100,
        window_ms=0.0,
        max_requests=8,
        batch_seconds=1.0,  # 100 samples of padded cost
    )
    core.start()
    try:
        # 100 + 100 does not fit a budget of 100, so each gets its own batch.
        results = core.submit_bulk(
            [np.zeros(10, dtype=np.float32), np.zeros(100, dtype=np.float32)], ("s",)
        )
        assert results == ["", ""]
    finally:
        core.stop()
    assert [len(group) for group in seen] == [1, 1]


def test_core_keeps_different_signatures_apart():
    from app.core import EngineCore

    calls: list[tuple] = []
    core = EngineCore(
        lambda wavs, ctx: (calls.append((ctx, len(wavs))), ["" for _ in wavs])[1],
        sample_rate=100,
        window_ms=0.0,
        max_requests=8,
        batch_seconds=10.0,
    )
    core.start()
    try:
        results = core.submit_bulk(
            [np.zeros(5, dtype=np.float32), np.zeros(5, dtype=np.float32)],
            ("greedy",),
            context="greedy",
        )
        assert results == ["", ""]
    finally:
        core.stop()
    # One signature, one launch, the context passed through verbatim.
    assert calls == [("greedy", 2)]


def test_core_propagates_model_errors():
    from app.core import EngineCore

    def boom(_wavs, _ctx):
        raise RuntimeError("cuda out of memory")

    core = EngineCore(
        boom, sample_rate=100, window_ms=0.0, max_requests=8, batch_seconds=10.0
    )
    core.start()
    try:
        with pytest.raises(RuntimeError, match="cuda out of memory"):
            core.submit_bulk([np.zeros(5, dtype=np.float32)], ("s",))
    finally:
        core.stop()


def test_core_sheds_when_the_queue_is_full():
    """Backpressure: a full queue refuses work instead of growing latency."""
    import threading
    import time

    from app.core import EngineBusyError, EngineCore

    release = threading.Event()
    entered = threading.Event()

    def slow(wavs, _ctx):
        entered.set()
        release.wait(timeout=5)
        return ["" for _ in wavs]

    core = EngineCore(
        slow,
        sample_rate=100,
        window_ms=0.0,
        max_requests=8,
        batch_seconds=10.0,
        max_queued_pieces=2,
    )
    core.start()

    def blocker():
        entered.set()
        release.wait(timeout=5)

    errors: list[BaseException] = []
    try:
        # Hold the model thread so anything submitted next stays queued.
        hold = threading.Thread(target=_collect_errors(errors, core.submit, blocker))
        hold.start()
        assert entered.wait(timeout=5)

        queued = threading.Thread(
            target=_collect_errors(
                errors,
                core.submit_bulk,
                [np.zeros(2, dtype=np.float32)] * 2,
                ("s",),
            )
        )
        queued.start()
        for _ in range(200):
            if core.queued_pieces == 2:
                break
            time.sleep(0.005)

        # The cap is two pieces; a third is refused outright.
        with pytest.raises(EngineBusyError, match="queue is full"):
            core.submit_bulk([np.zeros(2, dtype=np.float32)], ("s",))
    finally:
        release.set()
        core.stop()
    # A shutdown that shed the queued piece is expected, not a failure.
    assert not [e for e in errors if not isinstance(e, EngineBusyError)]


def test_core_preempts_bulk_with_interactive_work():
    """An interactive job jumps ahead of a queued sub-batch."""
    import threading
    import time

    from app.core import EngineBusyError, EngineCore

    first_started = threading.Event()
    release = threading.Event()
    order: list[str] = []

    def run(wavs, _ctx):
        if not first_started.is_set():
            first_started.set()
            release.wait(timeout=5)
        order.append("bulk")
        return ["" for _ in wavs]

    core = EngineCore(
        run,
        sample_rate=100,
        window_ms=0.0,
        max_requests=8,
        # A 100-sample budget puts the two 100-sample pieces in two sub-batches,
        # which is what gives the scheduler a boundary to preempt at.
        batch_seconds=1.0,
    )
    core.start()
    errors: list[BaseException] = []
    try:
        bulk = threading.Thread(
            target=_collect_errors(
                errors,
                core.submit_bulk,
                [np.zeros(100, dtype=np.float32), np.zeros(100, dtype=np.float32)],
                ("s",),
            )
        )
        bulk.start()
        assert first_started.wait(timeout=5)

        interactive = threading.Thread(
            target=_collect_errors(
                errors, core.submit, lambda: order.append("interactive")
            )
        )
        interactive.start()
        # Wait until it is actually queued, or the preemption check races it.
        for _ in range(200):
            if core.queued_interactive == 1:
                break
            time.sleep(0.005)
        release.set()

        interactive.join(timeout=5)
        bulk.join(timeout=5)
    finally:
        release.set()
        core.stop()
    # A shutdown mid-flight is expected; a scheduling failure is not.
    assert not [e for e in errors if not isinstance(e, EngineBusyError)]
    # Sub-batch 1 runs, the interactive job preempts sub-batch 2, then it runs.
    assert order == ["bulk", "interactive", "bulk"]


def test_core_dispatches_interactive_without_waiting_for_the_window():
    """The coalescing window must never delay an interactive job."""
    import time as _time

    from app.core import EngineCore

    core = EngineCore(
        lambda wavs, _ctx: ["" for _ in wavs],
        sample_rate=100,
        window_ms=500.0,  # a deliberately long gather
        max_requests=8,
        batch_seconds=10.0,
    )
    core.start()
    try:
        started = _time.monotonic()
        assert core.submit(lambda: "now") == "now"
        assert (_time.monotonic() - started) < 0.25
    finally:
        core.stop()


def test_subbatch_cap_splits_one_large_request():
    """A single big request must become several launches, not one.

    Without the cap its pieces all fit one forward pass, which the scheduler
    cannot preempt — so a live session would wait for the whole file. The cap
    is what creates the boundaries preemption needs.
    """
    from app.core import EngineCore

    seen: list[int] = []
    core = EngineCore(
        lambda wavs, _ctx: (seen.append(len(wavs)), ["" for _ in wavs])[1],
        sample_rate=100,
        window_ms=0.0,
        max_requests=8,
        batch_seconds=1000.0,  # room for everything...
        subbatch_seconds=1.0,  # ...but each pass covers at most 2 pieces
    )
    core.start()
    try:
        # 50-sample pieces: padded cost is 50*k, so a 100-sample budget admits
        # exactly two per pass.
        results = core.submit_bulk([np.zeros(50, dtype=np.float32)] * 5, ("s",))
        assert results == [""] * 5
    finally:
        core.stop()
    # 5 pieces, 2 per pass -> 3 launches instead of 1.
    assert seen == [2, 2, 1]


def test_subbatch_cap_lets_a_live_job_interrupt_a_long_file():
    """The regression: a long file must not block a live step end to end."""
    import threading
    import time

    from app.core import EngineBusyError, EngineCore

    release = threading.Event()
    first_done = threading.Event()
    order: list[str] = []

    def run(wavs, _ctx):
        order.append("bulk")
        if not first_done.is_set():
            first_done.set()
            release.wait(timeout=5)
        return ["" for _ in wavs]

    core = EngineCore(
        run,
        sample_rate=100,
        window_ms=0.0,
        max_requests=8,
        batch_seconds=1000.0,
        subbatch_seconds=0.1,  # a 10-sample pass: exactly one piece per launch
    )
    core.start()
    errors: list[BaseException] = []
    try:
        bulk = threading.Thread(
            target=_collect_errors(
                errors, core.submit_bulk, [np.zeros(10, dtype=np.float32)] * 4, ("s",)
            )
        )
        bulk.start()
        assert first_done.wait(timeout=5)

        live = threading.Thread(
            target=_collect_errors(
                errors, core.submit, lambda: order.append("interactive")
            )
        )
        live.start()
        for _ in range(200):
            if core.queued_interactive == 1:
                break
            time.sleep(0.005)
        release.set()

        live.join(timeout=5)
        bulk.join(timeout=5)
    finally:
        release.set()
        core.stop()
    assert not [e for e in errors if not isinstance(e, EngineBusyError)]
    # The live job lands after the first launch and before the remaining three,
    # not after the whole file.
    assert order[0] == "bulk"
    assert order[1] == "interactive"
    assert order.count("bulk") == 4


def test_engine_starts_a_core_when_loaded():
    """Loading the model always creates the model thread, batching or not."""
    engine = _engine()
    engine._asr = _StubAsr()
    # ``load`` returns the cached model without touching torch.
    engine.load()
    try:
        assert engine._core is not None
        assert engine._core.started
    finally:
        engine.close()


def test_transcribe_runs_through_the_core_without_a_lock():
    engine = _engine()
    stub = _StubAsr()
    engine._asr = stub
    engine._start_core()
    try:
        engine.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
        assert len(stub.run_calls) == 1
        assert engine.metrics()["core"]["batches_run"] == 1
    finally:
        engine.close()


# --------------------------------------------------------------------------- #
# HTTP API, with the model replaced by a scripted fake
# --------------------------------------------------------------------------- #


class _FakeSubmission:
    """Stands in for ``core.BulkSubmission``; returns scripted texts."""

    def __init__(self, texts):
        self._texts = list(texts)
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def result(self):
        return list(self._texts)


class FakeEngine:
    """Stands in for ``TranscriptionEngine``; never touches torch."""

    def __init__(self, segments=None, events=None):
        self.settings = replace(Settings.from_env(), preload=False)
        self._segments = segments or [Segment("xin chào", 0.0, 1.0)]
        self._events = events
        self.requests = 0
        self.loaded_at = 1_700_000_000.0
        self.load_error = None
        self.closed = False
        self.calls: list[dict] = []
        self.diarize_calls: list = []
        #: Every live session this engine handed out, for isolation assertions.
        self._live_sessions: list = []

    @property
    def is_loaded(self):
        return getattr(self, "_is_loaded", True)

    @is_loaded.setter
    def is_loaded(self, value):
        self._is_loaded = bool(value)

    def load(self):
        return self

    def warmup(self):
        return None

    def close(self):
        self.closed = True

    def describe_device(self):
        return "cpu (fake)"

    def info(self):
        return {
            "model": self.settings.served_model_name,
            "model_path": self.settings.model_path,
            "loaded": True,
            "device": "cpu",
            "language": "vi",
            "lm": False,
            "beam_width": self.settings.beam_width,
            "chunk_seconds": 0.48,
            "stream_step_seconds": 0.48,
            "left_chunks": None,
            "load_error": None,
            "load_seconds": 0.1,
            "loaded_at": self.loaded_at,
        }

    def metrics(self):
        return {"requests_total": self.requests, "loaded": True}

    def transcribe(self, wav, **kwargs):
        assert isinstance(wav, np.ndarray)
        self.calls.append(kwargs)
        self.requests += 1
        return list(self._segments)

    def transcribe_job(self, wav, **kwargs):
        assert isinstance(wav, np.ndarray)
        self.calls.append(kwargs)
        self.requests += 1
        offsets = [(0, len(wav))]
        return _FakeSubmission(list(self._segments)), offsets

    def finish_transcribe(self, submission, wav, offsets, *, diarize=None):
        self.diarize_calls.append(diarize)
        return list(self._segments)

    def iter_stream(self, wav, **kwargs):
        self.calls.append(kwargs)
        self.requests += 1
        if self._events is not None:
            yield from self._events
            return
        yield StreamEvent("partial", "xin", 0.0, 0.48)
        yield StreamEvent("final", "xin chào", 0.0, 1.2)
        yield StreamEvent("done", "", 0.0, len(wav) / SAMPLE_RATE)

    def new_live_session(
        self,
        left_chunks=None,
        chunk_seconds=None,
        use_lm=None,
        beam_width=None,
        diarize=None,
        vad_config=None,
        manual_commit=False,
    ):
        self.calls.append(
            {
                "left_chunks": left_chunks,
                "chunk_seconds": chunk_seconds,
                "use_lm": use_lm,
                "beam_width": beam_width,
                "diarize": diarize,
                "vad_config": vad_config,
                "manual_commit": manual_commit,
            }
        )
        self._live = FakeLiveSession(self)
        self._live_sessions.append(self._live)
        return self._live


class FakeLiveSession:
    def __init__(self, engine):
        self.engine = engine
        self._closed = False
        self.consumed_seconds = 0.0
        self._seen = 0
        #: Every block the server handed this session, for rejoin assertions.
        self.samples: list[np.ndarray] = []
        #: Mirrors the realtime ``turn_detection: null`` mode: the fake only
        #: emits a final on commit, never on trailing silence.
        self.manual_commit = False
        #: Every ``update_config`` call, for negotiation assertions.
        self.updates: list[dict] = []

    @property
    def partial(self):
        return ""

    def accept(self, samples):
        samples = np.asarray(samples, dtype=np.float32)
        self.samples.append(samples)
        self._seen += len(samples)
        self.consumed_seconds = self._seen / SAMPLE_RATE
        if self._seen >= int(0.48 * SAMPLE_RATE) and not self.manual_commit:
            text = (
                self.engine._segments[0].text
                if getattr(self.engine, "_segments", None)
                else "xin chào"
            )
            return [StreamEvent("final", text, 0.0, self.consumed_seconds)]
        return [StreamEvent("partial", "xin", 0.0, self.consumed_seconds)]

    def commit(self):
        # Like the real commit(): ends the utterance and consumes its window,
        # but keeps the stream open for the next turn.
        if self._seen == 0:
            return ""
        text = "kết thúc"
        self._seen = 0
        self.consumed_seconds = 0.0
        return text

    def flush(self):
        self._closed = True
        return "kết thúc"

    def clear(self):
        self.samples.clear()
        self._seen = 0
        self.consumed_seconds = 0.0

    def update_config(self, **kwargs):
        self.updates.append(kwargs)
        if "manual_commit" in kwargs:
            self.manual_commit = bool(kwargs["manual_commit"])

    def close(self):
        self._closed = True


def wav_bytes(seconds: float = 1.0, sample_rate: int = 8000) -> bytes:
    """A tiny WAV, written by hand so the test does not need soundfile."""
    import io
    import struct
    import wave

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        frames = bytearray()
        for i in range(int(seconds * sample_rate)):
            value = int(0.2 * 32767 * np.sin(2 * np.pi * 440.0 * i / sample_rate))
            frames += struct.pack("<h", value)
        handle.writeframes(bytes(frames))
    return buffer.getvalue()


@pytest.fixture()
def client(monkeypatch):
    from app import server

    fake = FakeEngine()
    monkeypatch.setattr(server, "engine", fake)
    with TestClient(server.app) as test_client:
        test_client.fake_engine = fake
        yield test_client


def _upload(client, **fields):
    data = {"file": ("a.wav", wav_bytes(), "audio/wav")}
    return client.post("/v1/audio/transcriptions", data=fields, files=data)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["loaded"] is True
    assert body["ready"] is True
    assert body["language"] == "vi"


def test_preload_failure_exits_the_process():
    import asyncio

    import pytest

    from app import server
    from app.engine import EngineNotReady

    class Failing(FakeEngine):
        def load(self):
            raise EngineNotReady("cuda out of memory")

    original = server.engine
    server.engine = Failing()
    try:

        async def enter():
            # The load now runs inside the lifespan, so the failure surfaces
            # while entering, before the server ever serves a request.
            async with server.lifespan(server.app):
                pass

        with pytest.raises(SystemExit):
            asyncio.run(enter())
    finally:
        server.engine = original


def test_ready_and_live_probes(client):
    # When loaded, /ready, /readyz, /live, /livez should succeed
    res_ready = client.get("/ready")
    assert res_ready.status_code == 200
    assert res_ready.json()["ready"] is True

    res_live = client.get("/live")
    assert res_live.status_code == 200
    assert res_live.json()["live"] is True

    # When engine is not loaded (e.g. downloading weights)
    client.fake_engine.is_loaded = False
    res_ready_loading = client.get("/ready")
    assert res_ready_loading.status_code == 503
    assert res_ready_loading.json()["ready"] is False
    assert res_ready_loading.json()["status"] == "loading"

    # Health with ?ready=true also returns 503 when not loaded
    res_health_ready = client.get("/health?ready=true")
    assert res_health_ready.status_code == 503

    # Reset
    client.fake_engine.is_loaded = True


def test_transcribe_rejects_when_not_ready(client):
    client.fake_engine.is_loaded = False
    response = _upload(client)
    assert response.status_code == 503
    payload = response.json()
    assert payload["error"]["code"] == "model_loading"
    assert "loading weights" in payload["error"]["message"]

    # Reset
    client.fake_engine.is_loaded = True


def test_metrics(client):
    body = client.get("/metrics").json()
    assert "requests_total" in body
    assert body["model"]


def test_models_endpoints(client):
    listing = client.get("/v1/models").json()
    assert listing["object"] == "list"
    assert listing["data"][0]["id"] == "QUAN-Transcribe-1.0"
    assert client.get("/v1/models/QUAN-Transcribe-1.0").status_code == 200
    # Aliases OpenAI clients commonly send.
    assert client.get("/v1/models/whisper-1").status_code == 200


def test_models_rejects_unknown(client):
    response = client.get("/v1/models/gpt-4o")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"


def test_transcribe_json(client):
    response = _upload(client)
    assert response.status_code == 200
    assert response.json() == {"text": "xin chào"}


def test_transcribe_text_and_srt(client):
    text = _upload(client, response_format="text")
    assert text.headers["content-type"].startswith("text/plain")
    assert text.text == "xin chào"

    srt = _upload(client, response_format="srt")
    assert "00:00:00,000 --> 00:00:01,000" in srt.text

    vtt = _upload(client, response_format="vtt")
    assert vtt.text.startswith("WEBVTT")


def test_transcribe_verbose_json(client):
    body = _upload(client, response_format="verbose_json").json()
    assert body["text"] == "xin chào"
    assert body["segments"][0]["text"] == " xin chào"
    assert body["duration"] > 0


def test_transcribe_ignores_unknown_custom_fields(client):
    # OpenAI tolerance: legacy custom fields are silently ignored, never a 400,
    # and they never reach the engine call.
    response = _upload(
        client,
        left_chunks="2",
        chunk_seconds="12.5",
        beam_width="8",
        use_lm="true",
        stream_partials="false",
        diarize="true",
        speaker_labels="true",
    )
    assert response.status_code == 200
    assert response.json() == {"text": "xin chào"}
    call = client.fake_engine.calls[-1]
    assert "left_chunks" not in call
    assert "chunk_seconds" not in call
    assert "beam_width" not in call
    assert "use_lm" not in call
    assert call["vad_override"] is None


def test_transcribe_chunking_strategy_auto_runs_the_adaptive_path(client):
    _upload(client, chunking_strategy="auto")
    assert client.fake_engine.calls[-1]["vad_override"] is None


def test_transcribe_chunking_strategy_server_vad_applies_to_this_request(client):
    from app import server

    strategy = (
        '{"type":"server_vad","threshold":0.65,'
        '"prefix_padding_ms":350,"silence_duration_ms":600}'
    )
    response = _upload(client, chunking_strategy=strategy)
    assert response.status_code == 200
    override = client.fake_engine.calls[-1]["vad_override"]
    assert override is not None
    assert override.threshold == 0.65
    assert override.speech_pad_ms == 350
    assert override.min_silence_ms == 600
    # Isolation: the deployment settings are untouched by the request.
    assert server.settings.vad.threshold == 0.5
    assert server.settings.vad.speech_pad_ms == 250


def test_transcribe_chunking_strategy_partial_fields_keep_defaults(client):
    _upload(
        client,
        chunking_strategy='{"type":"server_vad","threshold":0.2}',
    )
    override = client.fake_engine.calls[-1]["vad_override"]
    assert override.threshold == 0.2
    # Omitted fields fall back to the deployment defaults.
    assert override.speech_pad_ms == 250
    assert override.min_silence_ms == 300


def test_transcribe_rejects_bad_chunking_strategy(client):
    response = _upload(
        client, chunking_strategy='{"type":"server_vad","threshold":1.5}'
    )
    assert response.status_code == 400
    body = response.json()["error"]
    assert body["param"] == "chunking_strategy.threshold"
    assert body["code"] == "invalid_value"
    assert body["type"] == "invalid_request_error"


def test_transcribe_rejects_bad_format(client):
    response = _upload(client, response_format="yaml")
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "response_format"


def test_transcribe_rejects_bad_language(client):
    response = _upload(client, language="fr")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unsupported_language"


def test_transcribe_rejects_empty_file(client):
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_audio_file"


def test_transcribe_rejects_undecodable_audio(client):
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("junk.wav", b"not audio at all", "audio/wav")},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_audio_file"


def test_missing_file_is_an_openai_error(client):
    response = client.post("/v1/audio/transcriptions", data={"model": "x"})
    assert response.status_code == 400
    assert "error" in response.json()


def test_busy_engine_returns_503(client):
    """Backpressure surfaces as a retryable 503, not a hang."""
    from app import server
    from app.engine import EngineBusyError

    class BusyEngine(FakeEngine):
        def transcribe_job(self, wav, **kwargs):
            raise EngineBusyError(
                "the decode queue is full; retry once the backlog clears"
            )

    original = server.engine
    server.engine = BusyEngine()
    try:
        response = _upload(client)
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "server_busy"
    finally:
        server.engine = original


def test_unknown_route_uses_the_error_envelope(client):
    body = client.get("/nope").json()
    assert body["error"]["code"] == "not_found"


def test_streaming_sse(client):
    response = _upload(client, stream="true")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and line.strip() != "data: [DONE]"
    ]
    kinds = [e["type"] for e in events]
    assert "transcript.text.delta" in kinds
    assert "transcript.text.segment" in kinds
    assert kinds[-1] == "transcript.text.done"
    assert events[-1]["text"] == "xin chào"
    assert response.text.strip().endswith("data: [DONE]")

    # Check compatibility with GPUStack / OpenAI streaming parsers
    delta_events = [e for e in events if e["type"] == "transcript.text.delta"]
    assert len(delta_events) > 0
    assert "delta" in delta_events[0]
    assert "choices" in delta_events[0]
    assert delta_events[0]["choices"][0]["delta"]["content"] == delta_events[0]["text"]


def test_streaming_via_query_param(client):
    # Test query param ?stream=true (GPUStack / cURL URL format)
    response = client.post(
        "/v1/audio/transcriptions?stream=true",
        files={"file": ("a.wav", wav_bytes(), "audio/wav")},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.strip().endswith("data: [DONE]")


def test_streaming_surfaces_engine_errors(monkeypatch):
    from app import server

    class Exploding(FakeEngine):
        def iter_stream(self, wav, **kwargs):
            raise RuntimeError("cuda out of memory")
            yield  # pragma: no cover

    fake = Exploding()
    monkeypatch.setattr(server, "engine", fake)
    with TestClient(server.app) as test_client:
        response = test_client.post(
            "/v1/audio/transcriptions",
            data={"stream": "true"},
            files={"file": ("a.wav", wav_bytes(), "audio/wav")},
        )
    events = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and line.strip() != "data: [DONE]"
    ]
    errors = [e for e in events if e["type"] == "error"]
    assert errors, f"no error event in {events}"
    assert "cuda out of memory" in errors[0]["error"]["message"]


def test_websocket_live_transcription(client):
    with client.websocket_connect("/v1/audio/transcriptions/stream") as ws:
        created = ws.receive_json()
        assert created["type"] == "session.created"
        assert created["sample_rate"] == SAMPLE_RATE
        # 0.6 s is past one 0.48 s step, so the fake session emits a finished
        # utterance rather than a partial.
        ws.send_bytes(np.zeros(int(0.6 * SAMPLE_RATE), dtype="<f4").tobytes())
        event = ws.receive_json()
        assert event["type"] == "transcript.text.segment"
        assert event["text"] == "xin chào"
        ws.send_text("stop")
        done = ws.receive_json()
        assert done["type"] == "transcript.text.done"
        assert done["final"] is True
        assert ws.receive_json()["type"] == "session.closed"


def test_websocket_pings_and_rejects_unknown(client):
    with client.websocket_connect("/v1/audio/transcriptions/stream") as ws:
        ws.receive_json()
        ws.send_text("ping")
        assert ws.receive_json()["type"] == "pong"
        ws.send_text("banana")
        error = ws.receive_json()
        assert error["type"] == "error"
        ws.send_text("stop")
        ws.receive_json()
        ws.receive_json()


def test_websocket_rejects_bad_format(client):
    with client.websocket_connect("/v1/audio/transcriptions/stream?format=mp3") as ws:
        error = ws.receive_json()
        assert error["type"] == "error"
        assert "format" in error["error"]["message"]


def test_websocket_pcm16(client):
    with client.websocket_connect("/v1/audio/transcriptions/stream?format=pcm16") as ws:
        assert ws.receive_json()["format"] == "pcm16"
        ws.send_bytes(np.zeros(int(0.6 * SAMPLE_RATE), dtype="<i2").tobytes())
        assert ws.receive_json()["type"] in {
            "transcript.text.delta",
            "transcript.text.segment",
        }


def test_websocket_handles_short_trailing_byte(client):
    """A chunked sender can leave a partial float32 at the end of a frame."""
    with client.websocket_connect("/v1/audio/transcriptions/stream") as ws:
        ws.receive_json()
        payload = np.zeros(1000, dtype="<f4").tobytes() + b"\x00\x01"
        ws.send_bytes(payload)
        ws.send_text("stop")
        # The stray byte must be ignored, not raise: either a transcript event
        # or the closing frame arrives first.
        first = ws.receive_json()
        assert first["type"] in {"transcript.text.delta", "transcript.text.done"}


def test_websocket_pcm16_odd_byte_split_rejoins(client):
    """A pcm16 sample split across two frames is carried, not dropped."""
    fake = client.fake_engine
    original = np.arange(100, dtype="<i2")
    payload = original.tobytes()  # 200 bytes
    cut = 51  # odd byte boundary, so a sample straddles the two frames
    with client.websocket_connect("/v1/audio/transcriptions/stream?format=pcm16") as ws:
        ws.receive_json()
        ws.send_bytes(payload[:cut])
        ws.send_bytes(payload[cut:])
        ws.send_text("stop")
        ws.receive_json()
    live = fake._live
    rejoined = np.concatenate(live.samples) if live.samples else np.zeros(0, np.float32)
    assert len(rejoined) == 100
    assert np.allclose(rejoined, original.astype(np.float32) / 32768.0)


def test_websocket_f32_odd_byte_split_rejoins(client):
    """An f32 sample split across two frames is carried, not dropped."""
    fake = client.fake_engine
    original = (np.arange(100, dtype=np.float32) / 100).astype("<f4")
    payload = original.tobytes()  # 400 bytes
    cut = 51  # odd byte boundary inside the 13th sample
    with client.websocket_connect("/v1/audio/transcriptions/stream?format=f32") as ws:
        ws.receive_json()
        ws.send_bytes(payload[:cut])
        ws.send_bytes(payload[cut:])
        ws.send_text("stop")
        ws.receive_json()
    live = fake._live
    rejoined = np.concatenate(live.samples) if live.samples else np.zeros(0, np.float32)
    assert len(rejoined) == 100
    assert np.allclose(rejoined, original.astype(np.float32))


def test_websocket_shim_ignores_custom_query_params(client):
    # The deprecated shim carries no custom knobs: legacy query params are
    # ignored and never reach the live session.
    from app import server

    with client.websocket_connect(
        "/v1/audio/transcriptions/stream"
        "?left_chunks=3&use_lm=false&beam_width=6&diarize=true&speaker_labels=true"
    ) as ws:
        created = ws.receive_json()
        assert created["type"] == "session.created"
        assert "left_chunks" not in created
        assert "use_lm" not in created
        assert "beam_width" not in created
        assert "diarize" not in created
        ws.send_bytes(np.zeros(int(0.6 * SAMPLE_RATE), dtype="<f4").tobytes())
        assert ws.receive_json()["type"] == "transcript.text.segment"
        ws.send_text("stop")
        ws.receive_json()
    call = server.engine.calls[-1]
    assert call["left_chunks"] is None
    assert call["use_lm"] is None
    assert call["beam_width"] is None


def test_api_key_enforced(monkeypatch):
    from app import server

    monkeypatch.setattr(server, "engine", FakeEngine())
    monkeypatch.setattr(server, "settings", replace(server.settings, api_key="sk-test"))
    with TestClient(server.app) as client:
        assert client.get("/health").status_code == 200
        denied = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("a.wav", wav_bytes(), "audio/wav")},
        )
        assert denied.status_code == 401
        assert denied.json()["error"]["code"] == "invalid_api_key"

        allowed = client.post(
            "/v1/audio/transcriptions",
            headers={"Authorization": "Bearer sk-test"},
            files={"file": ("a.wav", wav_bytes(), "audio/wav")},
        )
        assert allowed.status_code == 200


# --------------------------------------------------------------------------- #
# production hardening
# --------------------------------------------------------------------------- #


def test_busy_engine_sends_retry_after(client):
    """A retryable 503 must tell the client when to retry."""
    from app import server
    from app.engine import EngineBusyError

    class BusyEngine(FakeEngine):
        def transcribe_job(self, wav, **kwargs):
            raise EngineBusyError("the decode queue is full", retry_after=7)

    original = server.engine
    server.engine = BusyEngine()
    try:
        response = _upload(client)
        assert response.status_code == 503
        assert response.headers["retry-after"] == "7"
    finally:
        server.engine = original


def test_not_ready_sends_retry_after(client):
    client.fake_engine.is_loaded = False
    try:
        response = _upload(client)
        assert response.status_code == 503
        assert response.headers["retry-after"] == "5"
    finally:
        client.fake_engine.is_loaded = True


def test_oversized_job_is_admitted_on_an_idle_engine():
    """A job larger than the queue cap must not be refused forever."""
    from app.core import EngineCore

    core = EngineCore(
        lambda wavs, _ctx: ["" for _ in wavs],
        sample_rate=100,
        window_ms=0.0,
        max_requests=8,
        batch_seconds=10.0,
        max_queued_pieces=4,
    )
    core.start()
    try:
        # Five pieces against a cap of four: previously an instant EngineBusyError
        # even though nothing else was queued.
        results = core.submit_bulk([np.zeros(5, dtype=np.float32)] * 5, ("s",))
        assert results == [""] * 5
        assert core.stats()["shed"] == 0
    finally:
        core.stop()


def test_upload_limit_is_enforced_while_reading(monkeypatch):
    """The size cap must apply before the whole body is buffered."""
    from app import server

    monkeypatch.setattr(server, "engine", FakeEngine())
    monkeypatch.setattr(server, "settings", replace(server.settings, max_upload_mb=1))
    with TestClient(server.app) as client:
        big = b"RIFF" + b"\0" * (2 * 1024 * 1024)
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("big.wav", big, "audio/wav")},
        )
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "payload_too_large"


def test_inflight_limit_refuses_with_503(monkeypatch):
    """Admission control sheds a burst instead of buffering it in memory."""
    from app import server

    monkeypatch.setattr(server, "engine", FakeEngine())
    with TestClient(server.app) as client:
        limiter = server.inflight
        original_limit = limiter.limit
        limiter.limit = 1
        # Hold the only slot, as an in-progress decode would.
        limiter.acquire()
        try:
            response = client.post(
                "/v1/audio/transcriptions",
                files={"file": ("a.wav", wav_bytes(), "audio/wav")},
            )
            assert response.status_code == 503
            assert response.json()["error"]["code"] == "server_busy"
            assert response.headers["retry-after"] == "1"
        finally:
            limiter.release()
        # Once released, the same request succeeds: the slot is not leaked.
        assert (
            client.post(
                "/v1/audio/transcriptions",
                files={"file": ("a.wav", wav_bytes(), "audio/wav")},
            ).status_code
            == 200
        )
        assert limiter.active == 0
        limiter.limit = original_limit


def test_parse_accepts_word_granularity():
    params = parse_transcription_form(
        _Form(
            {"file": object(), "response_format": "verbose_json"},
            {"timestamp_granularities[]": ["word"]},
        )
    )
    assert params.timestamp_granularities == ["word"]
    assert params.wants_words is True
    assert params.wants_timestamps is True


def test_parse_rejects_unknown_granularity():
    with pytest.raises(APIError) as excinfo:
        parse_transcription_form(
            _Form(
                {"file": object(), "response_format": "verbose_json"},
                {"timestamp_granularities[]": ["phoneme"]},
            )
        )
    assert excinfo.value.param == "timestamp_granularities[]"


def test_metrics_keeps_json_for_the_playground(client):
    body = client.get("/metrics").json()
    assert "requests_total" in body
    # Deployment paths stay off the scrape surface.
    assert "model_path" not in body
    assert "lm_path" not in body


def test_metrics_serves_openmetrics_for_scrapers(client):
    response = client.get(
        "/metrics", headers={"Accept": "application/openmetrics-text"}
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/openmetrics-text")
    text = response.text
    assert "quan_asr_requests_total 0" in text
    assert text.rstrip().endswith("# EOF")


def test_metrics_honours_api_key(monkeypatch):
    from app import server

    monkeypatch.setattr(server, "engine", FakeEngine())
    monkeypatch.setattr(server, "settings", replace(server.settings, api_key="sk-test"))
    with TestClient(server.app) as client:
        assert client.get("/metrics").status_code == 401
        allowed = client.get("/metrics", headers={"Authorization": "Bearer sk-test"})
        assert allowed.status_code == 200


def test_flush_of_a_too_short_buffer_returns_empty():
    """A flush before the first step must not raise IndexError."""
    from dataclasses import replace as _replace

    from app.engine import LiveStream

    class StubEngine:
        settings = _replace(Settings.from_env(), stream_step_seconds=0.48)

        def transcribe(self, _wav, **_kwargs):
            return []  # below MIN_PIECE_SECONDS: nothing decodes

    live = LiveStream(StubEngine())
    live._pending = np.zeros(SAMPLE_RATE // 20, dtype=np.float32)
    assert live.flush() == ""


# --------------------------------------------------------------------------- #
# rebuilt engine: config identity, languages, core, audio, vad, diarize, live
# --------------------------------------------------------------------------- #


def test_normalize_language():
    from app.config import normalize_language

    assert normalize_language("vi") == "vi"
    assert normalize_language("vi-VN") == "vi"
    assert normalize_language("vi_VN") == "vi"
    assert normalize_language("vietnamese") == "vi"
    assert normalize_language("auto") is None
    assert normalize_language("") is None
    assert normalize_language(None) is None
    assert normalize_language("en") == "en"
    assert normalize_language("english") == "en"
    with pytest.raises(ValueError):
        normalize_language("fr")


def test_checkpoint_identity_from_dict():
    from app.config import CheckpointIdentity

    identity = CheckpointIdentity.from_dict(
        {
            "model_type": "viegem-asr",
            "architectures": ["CTCModel"],
            "encoder_id": "google/embeddinggemma-2",
            "frame_rate": 25,
            "chunk_frames": 12,
            "max_left_chunks": 8,
            "vocab_size": 21031,
            "sample_rate": 16000,
        }
    )
    assert identity.model_type == "viegem-asr"
    assert identity.architectures == ("CTCModel",)
    assert identity.encoder_id == "google/embeddinggemma-2"
    assert identity.frame_rate == 25
    assert identity.chunk_frames == 12
    assert identity.max_left_chunks == 8
    assert identity.vocab_size == 21031
    assert identity.names == ("viegem-asr", "CTCModel", "google/embeddinggemma-2")


def test_checkpoint_identity_blank_id():
    from app.config import CheckpointIdentity

    assert CheckpointIdentity.from_dict({"blank_id": 0}).blank_id == 0
    assert CheckpointIdentity.from_dict({"pad_token_id": 3}).blank_id == 3


def test_checkpoint_identity_from_path_safetensors(tmp_path):
    import json

    from app.config import CheckpointIdentity

    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "quancutc", "encoder_id": "google/embeddinggemma-2"})
    )
    identity = CheckpointIdentity.from_path(str(tmp_path))
    assert identity.model_type == "quancutc"
    assert identity.encoder_id == "google/embeddinggemma-2"


def test_checkpoint_identity_missing_path_is_empty(tmp_path):
    from app.config import CheckpointIdentity

    assert CheckpointIdentity.from_path(str(tmp_path / "nope")).model_type is None
    assert CheckpointIdentity.from_path("").names == ()


def test_settings_new_defaults():
    settings = Settings.from_env()
    assert settings.shutdown_drain_seconds == 5.0
    assert settings.vad_short_bypass_s == 4.0
    assert settings.diarization_enabled is False
    assert settings.diarization_max_speakers == 8
    assert settings.hf_home is None


def test_settings_new_env_vars(monkeypatch):
    monkeypatch.setenv("SHUTDOWN_DRAIN_SECONDS", "2")
    monkeypatch.setenv("VAD_SHORT_BYPASS_S", "1.5")
    monkeypatch.setenv("DIARIZATION_ENABLED", "true")
    monkeypatch.setenv("DIARIZATION_MODEL", "/models/spk.onnx")
    monkeypatch.setenv("HF_HOME", "/cache/hf")
    settings = Settings.from_env()
    assert settings.shutdown_drain_seconds == 2.0
    assert settings.vad_short_bypass_s == 1.5
    assert settings.diarization_enabled is True
    assert settings.diarization_model == "/models/spk.onnx"
    assert settings.hf_home == "/cache/hf"


def test_core_retry_after_is_derived_from_the_backlog():
    from app.core import EngineBusyError, EngineCore

    ran: list[list] = []
    core = EngineCore(
        lambda wavs, ctx: ran.append(wavs) or [""] * len(wavs),
        sample_rate=SAMPLE_RATE,
        window_ms=0,
        max_requests=1,
        batch_seconds=600,
        max_queued_pieces=4,
    )
    # One second of model time decoded ten seconds of audio: drain rate 10x.
    core.model_seconds = 1.0
    core._samples_run = 10 * SAMPLE_RATE
    # Fill the queue with four 30 s pieces, then shed the fifth.
    for _ in range(4):
        core.submit_bulk_job([np.zeros(30 * SAMPLE_RATE, np.float32)], ("s",), None)
    with pytest.raises(EngineBusyError) as excinfo:
        core.submit_bulk_job([np.zeros(SAMPLE_RATE, np.float32)], ("s",), None)
    # 120 s queued at 10x drain rate -> 12 s, clamped to 1..30.
    assert excinfo.value.retry_after == 12
    core.stop(0)


def test_core_retry_after_clamps_to_thirty():
    from app.core import EngineBusyError, EngineCore

    core = EngineCore(
        lambda wavs, ctx: [""] * len(wavs),
        sample_rate=SAMPLE_RATE,
        window_ms=0,
        max_requests=1,
        batch_seconds=600,
        max_queued_pieces=2,
    )
    core.model_seconds = 100.0
    core._samples_run = SAMPLE_RATE  # one second per hundred seconds: 0.01x
    for _ in range(2):
        core.submit_bulk_job([np.zeros(30 * SAMPLE_RATE, np.float32)], ("s",), None)
    with pytest.raises(EngineBusyError) as excinfo:
        core.submit_bulk_job([np.zeros(SAMPLE_RATE, np.float32)], ("s",), None)
    assert excinfo.value.retry_after == 30
    core.stop(0)


def test_core_cancel_drops_queued_pieces():
    from app.core import EngineBusyError, EngineCore

    ran: list[list] = []
    core = EngineCore(
        lambda wavs, ctx: ran.append(wavs) or ["x"] * len(wavs),
        sample_rate=SAMPLE_RATE,
        window_ms=0,
        max_requests=1,
        batch_seconds=600,
    )
    core.start()
    # Occupy the model thread with a blocking interactive job.
    gate = threading.Event()
    blocker = threading.Thread(
        target=core.submit, args=(lambda: gate.wait(2.0),), daemon=True
    )
    blocker.start()
    gate.wait(0.5)
    submission = core.submit_bulk_job([np.zeros(SAMPLE_RATE, np.float32)], ("s",), None)
    submission.cancel()
    gate.set()
    blocker.join(2.0)
    with pytest.raises(EngineBusyError, match="cancelled"):
        submission.result()
    # The cancelled piece never reached the model.
    assert ran == []
    core.stop(0)


def test_core_stop_drains_before_failing():
    from app.core import EngineBusyError, EngineCore

    core = EngineCore(
        lambda wavs, ctx: ["ok"] * len(wavs),
        sample_rate=SAMPLE_RATE,
        window_ms=0,
        max_requests=1,
        batch_seconds=600,
    )
    core.start()
    submission = core.submit_bulk_job([np.zeros(SAMPLE_RATE, np.float32)], ("s",), None)
    # Drain window long enough for the piece to run: stop() waits it out.
    core.stop(drain_seconds=2.0)
    assert submission.result() == ["ok"]
    # A second stop with nothing queued fails immediately.
    with pytest.raises(EngineBusyError):
        core.submit_bulk_job([np.zeros(SAMPLE_RATE, np.float32)], ("s",), None)


def test_merge_never_crosses_speakers_and_preserves_them():
    from app.audio import Segment, merge_segments_by_sentence

    segments = [
        Segment("xin chao", 0.0, 1.0, speaker="SPEAKER_00"),
        Segment("ban co", 1.1, 2.0, speaker="SPEAKER_00"),
        Segment("khong", 2.1, 3.0, speaker="SPEAKER_01"),
    ]
    merged = merge_segments_by_sentence(segments)
    assert len(merged) == 2
    assert merged[0].text == "xin chao ban co"
    assert merged[0].speaker == "SPEAKER_00"
    assert merged[1].speaker == "SPEAKER_01"


def test_pad_for_decode_pads_short_pieces():
    from app.audio import MEL_FRAME_SAMPLES, pad_for_decode

    # 0.5 s of audio: under MIN_PADDED_SECONDS, so it is padded to 1 s and then
    # gains one mel frame of tail silence.
    wav = np.ones(8000, np.float32) * 0.5
    padded, _lead = pad_for_decode(wav, 0, 8000)
    assert len(padded) == 16000 + MEL_FRAME_SAMPLES


def test_pad_for_decode_is_hop_aligned_with_a_tail_frame():
    from app.audio import MEL_FRAME_SAMPLES, MEL_HOP_SAMPLES, pad_for_decode

    # A length that is not a whole number of mel frames is rounded up and given
    # a full tail frame, so the decoder never masks a partial last frame.
    wav = np.ones(1700, np.float32) * 0.5
    padded, _lead = pad_for_decode(wav, 0, 1700)
    assert len(padded) % MEL_HOP_SAMPLES == 0
    assert len(padded) >= 1700 + MEL_FRAME_SAMPLES


def test_pad_for_decode_gives_head_pieces_lead_in():
    from app.audio import HEAD_LEAD_IN_SAMPLES, pad_for_decode

    # A 1.5 s file at the head of the timeline: the first syllable must sit at
    # least one encoder chunk in, so the encoder has left context for it.
    wav = np.ones(int(1.5 * 16000), dtype=np.float32) * 0.5
    padded, lead = pad_for_decode(wav, 0, len(wav))
    assert lead == HEAD_LEAD_IN_SAMPLES
    assert len(padded) >= HEAD_LEAD_IN_SAMPLES + len(wav)


def test_estimate_noise_sigma_measures_quiet_floor():
    from app.audio import estimate_noise_sigma

    # A piece that is mostly loud speech with a quiet tail: the noise floor is
    # the quietest quarter's median RMS, so the speech does not raise it.
    speech = np.ones(12000, np.float32) * 0.5
    quiet = np.zeros(4000, np.float32)
    assert estimate_noise_sigma(np.concatenate([speech, quiet])) < 0.01
    # A fully digital-silent piece returns ~0, so its lead-in pad is silent too
    # instead of injecting hiss.
    assert estimate_noise_sigma(np.zeros(8000, np.float32)) == 0.0


def test_leading_silence_samples_measures_natural_pause():
    from app.audio import leading_silence_samples

    # A piece that opens with 0.3 s of silence then speech: the natural head
    # silence is measured, so the lead-in only pads the missing part.
    silence = np.zeros(4800, np.float32)
    speech = np.ones(8000, np.float32) * 0.5
    assert leading_silence_samples(np.concatenate([silence, speech])) == 4800
    # A piece that opens straight into speech has no natural lead-in.
    assert leading_silence_samples(speech) == 0


def test_pad_for_decode_pads_every_piece_with_noise_matched_lead_in():
    from app.audio import pad_for_decode

    # A piece after a VAD cut (start > 0) still gets the adaptive lead-in, and
    # the pad is the piece's measured noise, not a zero step.
    rng = np.random.default_rng(0)
    piece = rng.normal(0.0, 0.05, 8000).astype(np.float32)
    padded, lead = pad_for_decode(piece, 8000, 16000, lead_samples=7680)
    assert lead == 7680  # pure noise has no natural silence, so all is padded
    assert len(padded) >= 7680 + 8000
    head_pad = padded[:lead]
    assert float(np.std(head_pad)) > 0.0  # noise, not zeros


def test_pad_for_decode_counts_natural_silence_toward_lead_in():
    from app.audio import pad_for_decode

    # A piece that already opens with 0.2 s of silence only gets the missing
    # part of the lead-in padded, so the total front context is one chunk. The
    # piece is long enough that the short-piece floor does not interfere.
    lead = 7680
    natural = 3200
    silence = np.zeros(natural, np.float32)
    speech = np.ones(12000, np.float32) * 0.5
    padded, added = pad_for_decode(
        np.concatenate([silence, speech]), 0, natural + 12000, lead_samples=lead
    )
    assert added == lead - natural
    assert len(padded) >= lead + 12000


def test_lead_in_samples_derives_from_checkpoint_config(tmp_path):
    from app.engine import TranscriptionEngine

    (tmp_path / "config.json").write_text(
        json.dumps({"chunk_frames": 20, "frame_rate": 25})
    )
    engine = TranscriptionEngine(replace(Settings.from_env(), model_path=str(tmp_path)))
    # 20 frames / 25 fps * 16000 = 12800 samples of left context, not a
    # hardcoded constant.
    assert engine._lead_in_samples() == 12800


def test_lead_in_samples_falls_back_without_geometry(tmp_path):
    from app.engine import TranscriptionEngine

    engine = TranscriptionEngine(replace(Settings.from_env(), model_path=str(tmp_path)))
    # No config.json: fall back to one 0.48 s encoder chunk (12 / 25 * 16000).
    assert engine._lead_in_samples() == 7680


def test_word_timestamps_subtract_the_lead_in():
    from app.engine import TranscriptionEngine

    engine = TranscriptionEngine(Settings.from_env())

    class Asr:
        def decode_units(self, ids):
            return "▁ok" if ids == [5] else ""

    engine._asr = Asr()
    seg = Segment("", 0.0, 0.0)
    # One piece decoded with a 3200-sample lead-in; the word sits at frame 0 of
    # the padded piece, so its raw source-timeline start would be -0.2 s. The
    # clamp keeps every word span inside the piece's own [start, end], so it
    # lands at 0.0 instead of going negative.
    engine._attach_words([seg], [(0, 8000, 3200)], [np.array([5, 5, 0, 0])])
    assert seg.words
    assert seg.words[0].start == pytest.approx(0.0)
    assert seg.words[0].start >= 0.0


def test_engine_pads_pieces_at_the_decode_boundary():
    from app.engine import TranscriptionEngine

    captured: list[int] = []

    class CaptureAsr:
        device = "cpu"
        lm_decoder = None
        model = type("M", (), {"cfg": type("C", (), {"chunk_frames": 12})})()

        def _run(self, wavs, streaming, left_chunks, decoder, beam_width):
            captured.extend(len(w) for w in wavs)
            return ["x" for _ in wavs]

        def _forward(self, wavs, streaming, left_chunks):
            return None, None

    engine = TranscriptionEngine(replace(Settings.from_env(), chunk_seconds=30.0))
    engine._asr = CaptureAsr()
    # A 0.5 s file: one piece, under the 1 s floor, so the decode boundary must
    # pad it before the model sees it.
    engine.transcribe(np.ones(8000, np.float32) * 0.5)
    assert captured and all(n >= 16000 for n in captured)


def test_vad_short_clip_bypasses():
    from app.vad import VAD, VadConfig

    vad = VAD(VadConfig(enabled=True, short_bypass_s=4.0))
    short = np.zeros(2 * SAMPLE_RATE, np.float32)
    assert vad.regions(short, keep_silence=False) == [(0, 2 * SAMPLE_RATE)]


def test_stream_vad_latches_and_releases():
    from app.vad import StreamVAD, VadConfig

    vad = StreamVAD(VadConfig(enabled=True, threshold=0.5, min_silence_ms=100))
    loud = np.ones(512, np.float32) * 0.9
    quiet = np.zeros(512, np.float32)
    assert vad.process_frame(loud) is True
    assert vad.has_speech is True
    assert vad.process_frame(quiet) is False
    # The VAD no longer releases the latch on a short pause: silence_s climbs
    # monotonically and the Endpointer owns the utterance boundary. The latch
    # holds through the pause; only reset() clears it.
    for _ in range(4):
        assert vad.process_frame(quiet) is False
    assert vad.has_speech is True
    assert vad.silence_s > 0.0
    vad.reset()
    assert vad.has_speech is False
    assert vad.silence_s == 0.0


def test_noise_floor_tracks_snr():
    from app.vad import _NoiseFloor

    floor = _NoiseFloor(alpha=0.5, cap=1e-2)
    # A quiet frame sets a low floor.
    assert floor.update(1e-4) == pytest.approx(1e-4)
    # A loud speech frame raises the energy but barely moves the floor (slow
    # rise), so the noise estimate is not dragged up by speech.
    floor.update(9e-3)
    assert floor.floor < 1e-3
    # SNR is the latest peak energy over the floor, at least 1.
    assert floor.snr >= 1.0
    # Falling energy pulls the floor down quickly (fast fall).
    before = floor.floor
    floor.update(0.0)
    assert floor.floor < before


def test_adaptive_thresholds_scale_with_noise():
    from app.vad import VadConfig, adaptive_thresholds

    config = VadConfig(enabled=True, threshold=0.5, negative_ratio=0.35, snr_gain=0.5)
    # A clean channel (floor 0 -> -90 dBFS) keeps the base threshold.
    th_on, th_off = adaptive_thresholds(0.5, 0.35, 0.0, config)
    assert th_on == pytest.approx(0.5)
    assert th_off == pytest.approx(0.5 * 0.35)
    # A noisy channel (floor 0.2 -> -7 dBFS, past the -20 dBFS saturation)
    # lifts th_on by the full +0.15, a real shift, not the old +0.005 no-op.
    th_on2, th_off2 = adaptive_thresholds(0.5, 0.35, 0.2, config)
    assert th_on2 == pytest.approx(0.65)
    assert th_off2 == pytest.approx(th_on2 * 0.35)
    assert th_on2 - th_on > 0.05
    # A mid-noise channel (-45 dBFS) lifts partway, smoothly between the bounds.
    th_mid, _ = adaptive_thresholds(0.5, 0.35, 10 ** (-45 / 10), config)
    assert 0.5 < th_mid < 0.65


def test_vad_dynamic_preroll_rolls_back_to_floor():
    from app.vad import VadConfig, _probs_to_regions

    config = VadConfig(
        enabled=True,
        threshold=0.5,
        min_speech_ms=32,
        min_silence_ms=300,
        speech_pad_ms=0,
        preroll_ms=500,
    )
    # 4 silent windows at the noise floor, then a speech run.
    probs = np.array([0.0] * 4 + [0.9] * 3 + [0.0] * 3)
    energies = np.array([1e-5] * 4 + [9e-3] * 3 + [1e-5] * 3)
    regions = _probs_to_regions(probs, config, 10 * 512, energies)
    # The region head rolls back from the onset window to the last floor point,
    # so the soft onset before the threshold crossing is not cut.
    assert regions
    start, _ = regions[0]
    assert start < 4 * 512


def test_stream_vad_silence_is_monotonic():
    from app.vad import StreamVAD, VadConfig

    vad = StreamVAD(VadConfig(enabled=True, threshold=0.5, min_silence_ms=100))
    loud = np.ones(512, np.float32) * 0.9
    quiet = np.zeros(512, np.float32)
    vad.process_frame(loud)
    # After speech, each quiet window grows silence_s monotonically; it is never
    # reset by a latch release (the old 300 ms reset cut sentences short).
    prev = vad.silence_s
    for _ in range(6):
        vad.process_frame(quiet)
        assert vad.silence_s >= prev
        prev = vad.silence_s
    assert vad.silence_s > 0.0
    # A new speech frame resets the silence counter, not the latch.
    vad.process_frame(loud)
    assert vad.silence_s == 0.0
    assert vad.has_speech is True


def test_energy_backend_finds_loud_regions():
    from app.vad import VadConfig, _EnergyBackend, _probs_to_regions

    backend = _EnergyBackend(VadConfig(enabled=True))
    wav = np.concatenate(
        [np.zeros(SAMPLE_RATE, np.float32), np.ones(SAMPLE_RATE, np.float32)]
    )
    probs = backend.probabilities(wav)
    regions = _probs_to_regions(probs, backend.config, len(wav))
    assert regions and regions[0][0] >= SAMPLE_RATE // 2


def test_diarize_noop_returns_segments_unchanged():
    from app.audio import Segment
    from app.diarize import NoopDiarizer, label

    segments = [Segment("xin chao", 0.0, 1.0)]
    assert NoopDiarizer().assign(np.zeros(100, np.float32), segments) == segments
    assert NoopDiarizer().identify(np.zeros(100, np.float32)) == ""
    assert label(3) == "SPEAKER_03"


def test_diarize_from_settings_disabled():
    from app.diarize import NoopDiarizer, from_settings

    assert isinstance(from_settings(Settings.from_env()), NoopDiarizer)


class _FakeEmbedder:
    """Two orthogonal speakers keyed by the first sample of the utterance."""

    threshold = 0.5
    max_speakers = 8

    def _embedding(self, wav):
        return np.array([1.0, 0.0]) if wav[0] > 0 else np.array([0.0, 1.0])


def test_session_diarizer_clusters_across_finals():
    from app.diarize import SessionDiarizer

    d = SessionDiarizer(_FakeEmbedder())
    speaker_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    speaker_b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    # First utterance opens SPEAKER_00; the same speaker joins it.
    assert d.identify(speaker_a) == "SPEAKER_00"
    assert d.identify(speaker_a) == "SPEAKER_00"
    # A different speaker opens SPEAKER_01, and A still maps to SPEAKER_00.
    assert d.identify(speaker_b) == "SPEAKER_01"
    assert d.identify(speaker_a) == "SPEAKER_00"


class _MaxSpeakerEmbedder:
    """Hand out a distinct orthogonal vector per call so nothing ever joins."""

    threshold = 0.5
    max_speakers = 2

    def __init__(self):
        self.n = 0

    def _embedding(self, wav):
        vec = np.eye(8)[self.n % 8]
        self.n += 1
        return vec


def test_session_diarizer_respects_max_speakers():
    from app.diarize import SessionDiarizer

    d = SessionDiarizer(_MaxSpeakerEmbedder())
    wav = np.zeros(1600, np.float32)
    assert d.identify(wav) == "SPEAKER_00"
    assert d.identify(wav) == "SPEAKER_01"
    # Budget spent: a third distinct speaker folds into the closest cluster.
    assert d.identify(wav) in {"SPEAKER_00", "SPEAKER_01"}


def test_live_stream_owns_session_diarizer_when_diarizing():
    from app.diarize import OnnxDiarizer, SessionDiarizer
    from app.engine import LiveStream

    class _FakeOnnxDiarizer(OnnxDiarizer):
        def __init__(self):
            self.max_speakers = 8
            self.threshold = 0.5

        def _embedding(self, wav):
            return np.array([1.0, 0.0])

    stub = _ChunkStubAsr()
    engine, _session = _live_session(stub)
    engine._diarizer = _FakeOnnxDiarizer()

    on = LiveStream(engine, diarize=True)
    assert isinstance(on._diarizer, SessionDiarizer)
    off = LiveStream(engine, diarize=False)
    assert off._diarizer is None


class _ChunkStubAsr:
    """A stub whose window decode emits one unit id per loud 12-frame block.

    Each block of 12 frames (7680 samples) gets unit ``5 + block`` when its
    audio is loud, and stays blank when quiet, so a silent stretch decodes to
    empty text the way the real CTC model does. This lets the endpoint and
    LocalAgreement tests exercise a quiet tail that does not keep adding words.
    """

    def __init__(self):
        self.device = "cpu"
        self.lm_decoder = None
        self.model = type("M", (), {"cfg": type("C", (), {"chunk_frames": 12})})()
        self.forward_calls: list[tuple[int, bool, int | None]] = []
        self.run_calls: list[tuple[int, bool, int | None]] = []

    def _forward(self, wavs, streaming, left_chunks):
        audio = np.asarray(wavs[0], dtype=np.float32)
        self.forward_calls.append((len(audio), streaming, left_chunks))
        n_frames = len(audio) // 640
        vocab = 16
        logits = np.zeros((1, n_frames, vocab), dtype=np.float32)
        block_samples = 12 * 640
        for block in range(n_frames // 12):
            seg = audio[block * block_samples : (block + 1) * block_samples]
            if seg.size and float(np.max(np.abs(seg))) > 0.01:
                logits[0, block * 12 + 3, 5 + block] = 1.0
        return logits, np.array([n_frames])

    def decode_units(self, ids):
        return " ".join(f"u{i}" for i in ids)

    def _run(self, wavs, streaming, left_chunks, decoder, beam_width):
        self.run_calls.append((len(wavs), streaming, left_chunks))
        return ["FINAL" for _ in wavs]


def _live_session(stub, **overrides):
    from app.engine import TranscriptionEngine

    kwargs = {"stream_step_seconds": 0.48, "endpoint_s": 100.0}
    kwargs.update(overrides)
    settings = replace(Settings.from_env(), **kwargs)
    engine = TranscriptionEngine(settings)
    engine._asr = stub
    return engine, engine._new_live_session(left_chunks=1)


class _FakeCudaIds:
    """Mimics a CUDA tensor's argmax result: detach().cpu().numpy()."""

    def __init__(self, arr):
        self._arr = arr

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class _FakeCudaRow:
    def __init__(self, arr):
        self._arr = arr

    def argmax(self, dim):
        return _FakeCudaIds(self._arr.argmax(axis=dim))


class _FakeCudaTensor:
    """A 3D logits tensor that only supports the slicing _decode_window does."""

    def __init__(self, arr):
        self._arr = arr

    def __getitem__(self, idx):
        return _FakeCudaRow(self._arr[idx])


def test_decode_window_moves_cuda_argmax_to_cpu_once():
    # A CUDA forward returns a torch tensor; _decode_window must argmax the whole
    # window, move it to CPU once, then slice per chunk. np.ones_like on the raw
    # tensor would raise TypeError, so this fake exercises the detach().cpu() path.
    stub = _ChunkStubAsr()
    _engine, session = _live_session(stub)
    chunk = round(0.48 * SAMPLE_RATE)
    n_frames = chunk // 640  # one chunk is 12 frames
    arr = np.zeros((1, n_frames, 16), dtype=np.float32)
    arr[0, 3, 5] = 1.0  # unit 5 at frame 3, blanks elsewhere
    stub._forward = lambda wavs, streaming, left: (
        _FakeCudaTensor(arr),
        np.array([n_frames]),
    )
    texts = session._decode_window(np.zeros(chunk, np.float32))
    assert texts == ["u5"]


def test_live_stream_accept_emits_string_events():
    # The P0 tuple-unpack bug made _session_step return ((finals, partial),
    # partial), so a "final" event's text could be a list. Every event here must
    # carry a plain str, and one step emits at most one partial.
    stub = _ChunkStubAsr()
    engine, _session = _live_session(stub)
    from app.engine import LiveStream

    stream = LiveStream(engine)
    chunk = round(0.48 * SAMPLE_RATE)
    events = stream.accept(np.ones(chunk, np.float32))
    assert events
    for event in events:
        assert event.kind in {"partial", "final"}
        assert isinstance(event.text, str)
        assert not isinstance(event.text, (list, tuple))
    assert sum(1 for e in events if e.kind == "partial") <= 1


def test_iter_stream_finals_are_strings_and_done_is_last():
    stub = _ChunkStubAsr()
    engine, _session = _live_session(stub, endpoint_s=0.5)
    chunk = round(0.48 * SAMPLE_RATE)
    wav = np.concatenate(
        [
            np.ones(chunk, np.float32),
            np.ones(chunk, np.float32),
            np.zeros(3 * chunk, np.float32),
        ]
    )
    events = list(engine.iter_stream(wav))
    assert events[-1].kind == "done"
    finals = [e for e in events if e.kind == "final"]
    assert finals, "the quiet tail past the endpoint must finalise the utterance"
    for event in events:
        assert isinstance(event.text, str)
        assert not isinstance(event.text, (list, tuple))


def test_live_session_windows_and_freezes():
    stub = _ChunkStubAsr()
    _engine, session = _live_session(stub)
    chunk = round(0.48 * SAMPLE_RATE)

    # Step through four loud chunks. The window is left+2 = 3 chunks, so the
    # first chunk freezes (its audio and text move to the head) when the fourth
    # arrives. The partial is the whole utterance so far: the frozen head text
    # plus the live window's text, so chunk 0 is never dropped. The stub labels
    # units per window-local block, so a frozen chunk and the new window's first
    # block can share a label; the accumulation still carries every chunk.
    session.accept(np.ones(chunk, np.float32))
    assert session.partial == "u6"
    session.accept(np.ones(chunk, np.float32))
    assert session.partial == "u5 u6"
    session.accept(np.ones(chunk, np.float32))
    assert session.partial == "u5 u6 u7"
    assert len(session.head) == 0
    session.accept(np.ones(chunk, np.float32))
    assert session.partial == "u5 u5 u6 u7"
    assert len(session.head) == chunk  # chunk 0 frozen into the head
    # Every step decoded a window of at most 3 chunks, in streaming mode.
    assert all(call[1] is True for call in stub.forward_calls)
    assert all(call[0] <= 3 * chunk for call in stub.forward_calls)


def test_live_session_endpoint_redecodes_with_full_context():
    stub = _ChunkStubAsr()
    _engine, session = _live_session(stub, endpoint_s=0.5)
    chunk = round(0.48 * SAMPLE_RATE)
    session.accept(np.ones(chunk, np.float32))
    session.accept(np.ones(chunk, np.float32))
    session.accept(np.zeros(2 * chunk, np.float32))
    # A quiet tail past the endpoint with no new tokens ends the utterance.
    # The window-local stub keeps the partial at "u7" once the window is full,
    # so the fourth step is the first with an unchanged partial.
    finals, partial = session.accept(np.zeros(chunk, np.float32))
    assert finals == ["FINAL"]
    assert partial == ""
    # The final decode used full context (streaming=False, no left limit).
    assert stub.run_calls[-1] == (1, False, None)


def test_utterance_has_speech_latches_and_skips_trim():
    stub = _ChunkStubAsr()
    _engine, session = _live_session(stub, endpoint_s=100.0)
    chunk = round(0.48 * SAMPLE_RATE)
    # Feed ~5 s of loud audio. Once speech latches, the buffer is never trimmed
    # mid-sentence, so the head of a long utterance is not wiped (the old
    # keep_tail(1s) on the USE_VAD=false path dropped the first 7 s of a call).
    for _ in range(11):
        session.accept(np.ones(chunk, np.float32))
    assert len(session._buf) == 11 * chunk


def test_pretrim_is_chunk_aligned():
    stub = _ChunkStubAsr()
    _engine, session = _live_session(stub, endpoint_s=100.0)
    chunk = round(0.48 * SAMPLE_RATE)
    # Feed silence (no speech) past the 3 s trim threshold. The trim only runs
    # before speech and always keeps a whole number of chunks, so the window
    # geometry never shifts mid-utterance.
    for _ in range(8):
        session.accept(np.zeros(chunk, np.float32))
    assert len(session._buf) % chunk == 0
    assert len(session._buf) < 8 * chunk  # the trim fired and shed the head


def test_partial_accumulates_so_chunk_zero_is_never_lost():
    stub = _ChunkStubAsr()
    _engine, session = _live_session(stub, endpoint_s=100.0)
    chunk = round(0.48 * SAMPLE_RATE)
    # Drive five loud chunks. session.partial is the whole utterance so far: the
    # frozen head text plus the live window's text. Chunk 0's word is present in
    # every partial from the first step onward, even after it freezes out of the
    # window (the old texts[-1] dropped it).
    for _ in range(5):
        session.accept(np.ones(chunk, np.float32))
        assert "u6" in session.partial


def test_live_stream_flush_pushes_the_sub_step_tail():
    stub = _ChunkStubAsr()
    engine, _session = _live_session(stub)
    from app.engine import LiveStream

    stream = LiveStream(engine)
    chunk = round(0.48 * SAMPLE_RATE)
    stream.accept(np.zeros(chunk, np.float32))
    # A tail under one step is pushed into the session before the flush.
    stream._pending = np.zeros(chunk // 2, np.float32)
    text = stream.flush()
    assert text == "FINAL"
    assert stream._session.last_final_audio.size > 0


def test_pre_session_flush_decodes_directly():
    from app.engine import LiveStream

    class StubEngine:
        settings = Settings.from_env()

        def transcribe(self, _wav, **_kwargs):
            from app.audio import Segment

            return [Segment("xin chao", 0.0, 0.5)]

    stream = LiveStream(StubEngine())
    stream._pending = np.zeros(SAMPLE_RATE // 2, np.float32)
    assert stream.flush() == "xin chao"
    assert stream._closed is True


def test_live_stream_commit_keeps_the_stream_open():
    # commit() ends the utterance but not the stream: a second turn on the
    # same LiveStream still decodes, while flush() stays terminal.
    from app.engine import LiveStream

    class StubEngine:
        settings = Settings.from_env()

        def _submit(self, call):
            return call()

        def transcribe(self, _wav, **_kwargs):
            from app.audio import Segment

            return [Segment("xin chao", 0.0, 0.5)]

    stream = LiveStream(StubEngine())
    stream._pending = np.zeros(SAMPLE_RATE // 2, np.float32)
    assert stream.commit() == "xin chao"
    assert stream._closed is False
    stream._pending = np.zeros(SAMPLE_RATE // 2, np.float32)
    assert stream.commit() == "xin chao"
    assert stream._closed is False
    # Nothing pending: the terminal flush closes the stream.
    assert stream.flush() == ""
    assert stream._closed is True


def test_live_stream_clear_discards_pending_audio():
    from app.engine import LiveStream

    class StubEngine:
        settings = Settings.from_env()

        def _submit(self, call):
            return call()

        def transcribe(self, _wav, **_kwargs):
            return []

    stream = LiveStream(StubEngine())
    stream._pending = np.zeros(SAMPLE_RATE, np.float32)
    stream.clear()
    assert stream._pending.size == 0
    # The cleared stream commits nothing: no stale audio survives.
    assert stream.commit() == ""


def test_live_session_manual_commit_skips_the_endpoint():
    # manual_commit (turn_detection: null) keeps the utterance open past the
    # endpoint rule; only flush finalises it.
    stub = _ChunkStubAsr()
    _engine, session = _live_session(stub, endpoint_s=0.05)
    session.manual_commit = True
    chunk = round(0.48 * SAMPLE_RATE)
    finals, _partial = session.accept(np.ones(chunk, np.float32))
    assert finals == []
    # A long quiet tail would endpoint at 0.05 s patience; manual mode holds.
    finals, _partial = session.accept(np.zeros(4 * chunk, np.float32))
    assert finals == []
    assert session.flush() == "FINAL"


def test_live_session_endpoint_fires_without_manual_commit():
    stub = _ChunkStubAsr()
    _engine, session = _live_session(stub, endpoint_s=0.05)
    chunk = round(0.48 * SAMPLE_RATE)
    session.accept(np.ones(chunk, np.float32))
    finals, _partial = session.accept(np.zeros(4 * chunk, np.float32))
    assert finals == ["FINAL"]


def test_transcribe_job_vad_override_is_per_request():
    # A chunking_strategy override builds a per-request VAD and never mutates
    # the deployment settings or the shared VAD config.
    from app.engine import TranscriptionEngine

    stub = _ChunkStubAsr()
    settings = replace(Settings.from_env(), use_vad=True, vad_threshold=0.5)
    engine = TranscriptionEngine(settings)
    engine._asr = stub
    override = replace(settings.vad, threshold=0.9, min_silence_ms=700)
    submission, _offsets = engine.transcribe_job(
        np.ones(SAMPLE_RATE, np.float32), vad_override=override
    )
    assert submission.result() == ["FINAL"]
    # The shared detector keeps the deployment config untouched.
    assert engine._vad.config.threshold == 0.5
    assert engine._vad.config.min_silence_ms == 300


def test_sse_starts_with_the_session_event(client):
    response = _upload(client, stream="true")
    first = json.loads(response.text.splitlines()[0][6:])
    assert first["type"] == "transcript.text.session"
    assert first["model"]
    assert first["language"] == "vi"
    # The SSE session event carries no internal model knobs.
    assert "left_chunks" not in first
    assert "use_lm" not in first
    assert "beam_width" not in first


def test_transcribe_diarize_follows_settings_not_the_request(client, monkeypatch):
    # Diarization is an operator setting now: the per-request ``diarize`` field
    # is gone, and the engine falls back to settings when nobody overrides.
    from app import server

    monkeypatch.setattr(
        server, "settings", replace(server.settings, diarization_enabled=True)
    )
    _upload(client, diarize="false")
    assert client.fake_engine.diarize_calls[-1] is None


def test_model_recognition_accepts_identity_names(client, monkeypatch):
    from app import server
    from app.config import CheckpointIdentity

    monkeypatch.setattr(
        server,
        "identity",
        CheckpointIdentity(
            model_type="viegem-asr",
            architectures=("CTCModel",),
            encoder_id="google/embeddinggemma-2",
        ),
    )
    assert client.get("/v1/models/viegem-asr").status_code == 200
    assert client.get("/v1/models/CTCModel").status_code == 200
    assert client.get("/v1/models/nope").status_code == 404


def test_auto_tune_fills_unset_knobs():
    from app.config import auto_tune

    # No torch in the test env: the device resolves to cpu and every formula
    # follows the spec table in docs/research/python-rebuild-spec.md.
    settings = auto_tune(Settings.from_env())
    assert settings.device == "cpu"
    assert settings.batch_seconds == 60.0
    assert settings.subbatch_seconds == 30.0
    assert settings.microbatch_max_wait_ms == 10.0
    assert settings.microbatch_max_requests == 4
    assert 32 <= settings.max_queue <= 512
    # No admission cap: the queue is the only backpressure.
    assert settings.max_inflight_requests == 0
    # Checkpoint unreadable (repo id, not downloaded): spec fallbacks.
    assert settings.left_chunks == 8
    assert settings.stream_step_seconds == 0.48
    assert settings.use_lm is False
    assert settings.served_model_name == "QUAN-Transcribe-1.0"


def test_auto_tune_keeps_explicit_env(monkeypatch):
    from app.config import auto_tune

    monkeypatch.setenv("DEVICE", "cuda")
    monkeypatch.setenv("MAX_QUEUE", "7")
    monkeypatch.setenv("LEFT_CHUNKS", "3")
    settings = auto_tune(Settings.from_env())
    assert settings.device == "cuda"
    assert settings.max_queue == 7
    assert settings.left_chunks == 3


def test_auto_tune_reads_checkpoint_geometry(tmp_path, monkeypatch):
    from app.config import auto_tune

    (tmp_path / "config.json").write_text(
        json.dumps({"chunk_frames": 12, "frame_rate": 25, "max_left_chunks": 6})
    )
    monkeypatch.setenv("MODEL_PATH", str(tmp_path))
    settings = auto_tune(Settings.from_env())
    assert settings.stream_step_seconds == 12 / 25
    assert settings.left_chunks == 6


def test_auto_tune_derives_served_name_from_model_path(monkeypatch):
    from app.config import auto_tune

    monkeypatch.setenv("MODEL_PATH", "/models/VieGem-ASR")
    settings = auto_tune(Settings.from_env())
    assert settings.served_model_name == "VieGem-ASR"


def test_native_output_contract_across_all_transports(monkeypatch):
    """The model's raw text reaches HTTP, SSE and WebSocket byte for byte.

    The string carries punctuation, casing and digits that a punctuation,
    capitalization or ITN stage would rewrite. The native output contract
    forbids those stages, so every transport must return it unchanged.
    """
    from app import server

    raw = "Xin chào, THẾ GIỚI! 123 €"
    fake = FakeEngine(
        segments=[Segment(raw, 0.0, 1.0)],
        events=[
            StreamEvent("final", raw, 0.0, 1.0),
            StreamEvent("done", "", 0.0, 1.0),
        ],
    )
    monkeypatch.setattr(server, "engine", fake)
    with TestClient(server.app) as client:
        # Offline HTTP.
        body = _upload(client).json()
        assert body["text"] == raw
        # SSE.
        response = _upload(client, stream="true")
        events = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line.strip() != "data: [DONE]"
        ]
        finals = [e for e in events if e["type"] == "transcript.text.segment"]
        assert finals and finals[0]["text"] == raw
        # WebSocket.
        with client.websocket_connect("/v1/audio/transcriptions/stream") as ws:
            ws.receive_json()  # session.created
            ws.send_bytes(np.zeros(int(0.6 * SAMPLE_RATE), dtype="<f4").tobytes())
            event = ws.receive_json()
            assert event["type"] == "transcript.text.segment"
            assert event["text"] == raw


# --------------------------------------------------------------------------- #
# P1: live batching, priority, shared VAD sessions, length buckets
# --------------------------------------------------------------------------- #


def _core(run_batch, **overrides):
    from app.core import EngineCore

    kwargs = {
        "sample_rate": SAMPLE_RATE,
        "window_ms": 0,
        "max_requests": 8,
        "batch_seconds": 60,
        "interactive_window_ms": 0,
    }
    kwargs.update(overrides)
    return EngineCore(run_batch, **kwargs)


class _BatchSession:
    """A live session stand-in that records when it commits."""

    chunk_frames = 12

    def __init__(self, name="s"):
        self.name = name

    def prepare(self, block, vad_state=None):
        return block, None

    def commit(self, window, texts, hard_final=""):
        return ([], "p")

    def _final(self, wav):
        return ""


def _live_step(session, signature=(True, 1)):
    from app.core import _LiveStep

    return _LiveStep(
        session=session,
        block=np.zeros(7680, np.float32),
        vad_state=None,
        signature=signature,
        left_chunks=1,
        chunk_frames=12,
        decode_units=lambda ids: "",
    )


def test_live_steps_of_one_signature_batch_into_one_forward():
    batches: list[int] = []

    def run_forward(wavs, streaming, left):
        batches.append(len(wavs))
        return np.zeros((len(wavs), 12, 16), np.float32), np.array([12] * len(wavs))

    core = _core(lambda wavs, ctx: ["" for _ in wavs], run_forward=run_forward)
    steps = [_live_step(_BatchSession()) for _ in range(3)]
    core._run_live_queue(steps)
    assert batches == [3]


def test_live_steps_of_different_signatures_do_not_batch():
    batches: list[int] = []

    def run_forward(wavs, streaming, left):
        batches.append(len(wavs))
        return np.zeros((len(wavs), 12, 16), np.float32), np.array([12] * len(wavs))

    core = _core(lambda wavs, ctx: ["" for _ in wavs], run_forward=run_forward)
    steps = [
        _live_step(_BatchSession(), (True, 1)),
        _live_step(_BatchSession(), (True, 2)),
    ]
    core._run_live_queue(steps)
    assert batches == [1, 1]


def test_dispatch_runs_realtime_before_replay_before_bulk():
    order: list[str] = []

    def run_forward(wavs, streaming, left):
        return np.zeros((len(wavs), 12, 16), np.float32), np.array([12] * len(wavs))

    class OrderedSession(_BatchSession):
        def commit(self, window, texts, hard_final=""):
            order.append(self.name)
            return ([], "p")

    def run_batch(wavs, ctx):
        order.append("bulk")
        return ["" for _ in wavs]

    core = _core(
        run_batch,
        run_forward=run_forward,
        split_logits=lambda logits, lens, i, cf, du: ["x"],
    )
    from app.core import _Job, _Piece

    job = _Job(signature=(False,), context=(False, None, None, 32), pieces=1)
    piece = _Piece(job, np.zeros(100, np.float32), 0)
    core._dispatch(
        [],
        [_live_step(OrderedSession("realtime"))],
        [_live_step(OrderedSession("replay"))],
        [piece],
    )
    assert order == ["realtime", "replay", "bulk"]


def test_stream_vad_shares_pooled_silero_sessions():
    from app.vad import StreamVAD, VadConfig

    class FakeModel:
        def __init__(self):
            self.resets = 0

        def reset_states(self):
            self.resets += 1

    class FakeSharedBackend:
        """Duck-types ``_SileroBackend``'s session pool without torch."""

        def __init__(self):
            self.pool: list[FakeModel] = []
            self.created: list[FakeModel] = []

        def acquire_session(self, *, share_fallback=True):
            if self.pool:
                return self.pool.pop()
            model = FakeModel()
            self.created.append(model)
            return model

        def release_session(self, session):
            if session is not None:
                session.reset_states()
                self.pool.append(session)

        def probabilities(self, window):
            return np.array([0.9])

    shared = FakeSharedBackend()
    vad = StreamVAD(VadConfig(enabled=True, threshold=0.5), backend=shared)
    vad.process_frame(np.ones(512, np.float32))
    assert vad.has_speech
    first = vad._session
    vad.reset()
    assert vad._session is None  # released back to the pool
    assert shared.pool == [first]
    vad.process_frame(np.ones(512, np.float32))
    # The pool reuses the released session, so no second model was loaded.
    assert vad._session is first
    assert len(shared.created) == 1


def test_length_buckets_pad_pieces_to_fixed_shapes():
    from app.core import _Job, _Piece

    core = _core(lambda wavs, ctx: ["" for _ in wavs], length_buckets=(1.0, 2.0))
    job = _Job(signature=(False,), context=(False, None, None, 32), pieces=2)
    short = _Piece(job, np.zeros(500, np.float32), 0)  # 0.03 s -> 1 s bucket
    long = _Piece(job, np.zeros(25000, np.float32), 1)  # 1.56 s -> 2 s bucket
    core._pack([short, long])
    assert len(short.wav) == 1 * SAMPLE_RATE
    assert len(long.wav) == 2 * SAMPLE_RATE


def test_vad_min_speech_keeps_a_short_syllable():
    from app.vad import VadConfig, _probs_to_regions

    config = VadConfig(
        enabled=True,
        threshold=0.5,
        min_speech_ms=120,
        min_silence_ms=300,
        speech_pad_ms=0,
    )
    # 4 windows = 128 ms of speech, above the 120 ms floor, then 9 silent windows.
    probs = np.array([0.9] * 4 + [0.0] * 9)
    regions = _probs_to_regions(probs, config, 13 * 512)
    assert regions == [(0, 4 * 512)]
    # Peak-confidence gating: even a strict 250 ms duration floor keeps this
    # 128 ms syllable, because its 0.9 peak clears peak_gate. The hard duration
    # floor alone would have swallowed it.
    strict = VadConfig(
        enabled=True,
        threshold=0.5,
        min_speech_ms=250,
        min_silence_ms=300,
        speech_pad_ms=0,
    )
    assert _probs_to_regions(probs, strict, 13 * 512) == [(0, 4 * 512)]
    # A short run that is both under the duration floor and under the adaptive
    # peak gate (0.6 here) is dropped by both rules.
    weak = np.array([0.55] * 4 + [0.0] * 9)
    assert _probs_to_regions(weak, strict, 13 * 512) == []


def test_vad_pads_the_tail_of_a_region():
    from app.vad import VadConfig, _probs_to_regions

    config = VadConfig(
        enabled=True,
        threshold=0.5,
        min_speech_ms=120,
        min_silence_ms=64,
        speech_pad_ms=250,
    )
    probs = np.array([0.0, 0.9, 0.9, 0.9, 0.9, 0.0, 0.0, 0.0])
    total = 20 * 512
    regions = _probs_to_regions(probs, config, total)
    pad = round(250 / 32) * 512  # 8 windows of tail padding
    # Head clamps to 0; tail extends the region by the full pad, not just the head.
    assert regions == [(0, 5 * 512 + pad)]


# --------------------------------------------------------------------------- #
# P0: production hardening (batched D2H, finals split, bounded pool, VAD,
#     WebSocket cap, ffmpeg timeout, buckets gate)
# --------------------------------------------------------------------------- #


class _CountingTensor:
    """A numpy-backed stand-in for a CUDA tensor that counts device ops.

    ``split_window_batch`` must run exactly one ``argmax`` and one
    ``detach().cpu()`` over a whole live batch. This records those calls so the
    test can prove the batch is not split into per-piece device transfers.
    """

    def __init__(self, arr, counter):
        self._arr = arr
        self._c = counter

    def argmax(self, dim):
        self._c["argmax"] += 1
        return _CountingTensor(self._arr.argmax(dim), self._c)

    def detach(self):
        self._c["detach"] += 1
        return self

    def cpu(self):
        self._c["cpu"] += 1
        return self

    def numpy(self):
        return self._arr


def test_split_window_batch_is_one_argmax_one_d2h():
    from app.engine import _window_texts, split_window_batch

    raw = np.random.default_rng(0).standard_normal((3, 24, 7)).astype(np.float32)
    lens = np.array([24, 12, 24])
    counter = {"argmax": 0, "detach": 0, "cpu": 0}
    fake = _CountingTensor(raw, counter)

    def decode_units(ids):
        return "".join(chr(97 + int(i)) for i in ids)

    batched = split_window_batch(fake, lens, 12, decode_units)

    # One argmax and one device-to-host transfer for the whole batch of three.
    assert counter == {"argmax": 1, "detach": 1, "cpu": 1}
    # And it matches the per-piece splitter exactly.
    per = [_window_texts(raw, lens, i, 12, decode_units) for i in range(3)]
    assert batched == per


class _FinalSession:
    """A live session that always ends with one pending final."""

    decoder = None
    beam_width = 32

    def __init__(self, events, name="s"):
        self._events = events
        self.name = name

    def prepare(self, block, vad_state=None):
        return np.zeros(7680, np.float32), None

    def commit(self, window, texts, hard_cut=None):
        self._events.append(f"commit:{self.name}")
        return [(np.zeros(1600, np.float32), "endpoint")], "partial"

    def prepare_final(self, wav):
        return np.zeros(1600, np.float32)


def test_live_batch_commits_before_final_forward():
    events: list[str] = []

    def run_batch(wavs, ctx):
        events.append("final_forward")
        return ["final"] * len(wavs)

    core = _core(
        run_batch,
        run_forward=lambda w, s, left: (
            np.zeros((len(w), 12, 16), np.float32),
            np.array([12] * len(w)),
        ),
        split_logits_batch=lambda lg, lens, cf, du: [["x"] for _ in lens],
    )
    step = _live_step(_FinalSession(events, "a"))
    core._run_live_group([step])
    # The partial commits before the final forward runs.
    assert events == ["commit:a", "final_forward"]
    assert step.result == (["final"], "partial")
    assert step.done.is_set()


def test_finals_of_two_sessions_batch_into_one_forward():
    calls: list[int] = []

    def run_batch(wavs, ctx):
        calls.append(len(wavs))
        return ["f"] * len(wavs)

    core = _core(
        run_batch,
        run_forward=lambda w, s, left: (
            np.zeros((len(w), 12, 16), np.float32),
            np.array([12] * len(w)),
        ),
        split_logits_batch=lambda lg, lens, cf, du: [["x"] for _ in lens],
    )
    events: list[str] = []
    step_a = _live_step(_FinalSession(events, "a"), (True, 1))
    step_b = _live_step(_FinalSession(events, "b"), (True, 1))
    core._run_live_group([step_a, step_b])
    # One full-context forward carrying both finals, not two.
    assert calls == [2]
    assert step_a.result == (["f"], "partial")
    assert step_b.result == (["f"], "partial")


def test_live_group_records_all_five_stage_timers():
    core = _core(
        lambda wavs, ctx: ["f"] * len(wavs),
        run_forward=lambda w, s, left: (
            np.zeros((len(w), 12, 16), np.float32),
            np.array([12] * len(w)),
        ),
        split_logits_batch=lambda lg, lens, cf, du: [["x"] for _ in lens],
    )
    step = _live_step(_FinalSession([], "a"), (True, 1))
    core._run_live_group([step])
    # Every stage of the live batch lands in its ring, so /metrics can report
    # prepare / forward / split / commit / final percentiles.
    for stage in ("prepare", "forward", "split", "commit", "final"):
        assert len(core._stage_ms[stage]) == 1, stage
    snapshot = core.stats()
    assert snapshot["stage_p95_ms"]["forward"] is not None


def test_live_group_records_ttft_on_onset():
    class _OnsetSession:
        chunk_frames = 12
        _onset = True

        def prepare(self, block, vad_state=None):
            return block, None

        def commit(self, window, texts, hard_cut=None):
            return ([], "p")

        def _final(self, wav):
            return ""

    core = _core(
        lambda wavs, ctx: ["f"] * len(wavs),
        run_forward=lambda w, s, left: (
            np.zeros((len(w), 12, 16), np.float32),
            np.array([12] * len(w)),
        ),
        split_logits_batch=lambda lg, lens, cf, du: [["x"] for _ in lens],
    )
    step = _live_step(_OnsetSession(), (True, 1))
    core._run_live_group([step])
    # The onset step's time-to-first-partial lands in the ring and stats.
    assert len(core._ttft) == 1
    assert core.stats()["ttft_p95_ms"] is not None


def test_bulk_stats_report_rtfx_and_batch_percentiles():
    from app.core import EngineCore

    core = EngineCore(
        lambda wavs, ctx: ["ok"] * len(wavs),
        sample_rate=SAMPLE_RATE,
        window_ms=0,
        max_requests=4,
        batch_seconds=60,
    )
    core.start()
    try:
        submission = core.submit_bulk_job(
            [np.zeros(SAMPLE_RATE, np.float32)], ("s",), None
        )
        assert submission.result() == ["ok"]
    finally:
        core.stop(0)
    snapshot = core.stats()
    # One batch ran: RTFx and the batch-size percentiles are defined.
    assert snapshot["rtfx"] is not None
    assert snapshot["batch_size_p50"] == 1
    assert snapshot["batch_size_p95"] == 1


def test_metrics_exposes_compile_fallbacks():
    from app.engine import TranscriptionEngine

    engine = TranscriptionEngine(Settings.from_env())
    assert engine.metrics()["compile_fallbacks"] == 0
    engine._compile_fallback = True
    assert engine.metrics()["compile_fallbacks"] == 1


def test_deferred_pool_semaphore_bounds_inflight():
    core = _core(lambda w, c: [], deferred_pool_max_inflight=2)
    sem = core._deferred_sem
    assert sem is not None
    # Two batches may be in flight; a third must wait for the bound.
    assert sem.acquire(timeout=0)
    assert sem.acquire(timeout=0)
    assert not sem.acquire(timeout=0.05)
    # Releasing one slot lets the next batch through.
    sem.release()
    assert sem.acquire(timeout=0)


def test_deferred_inflight_returns_to_zero_after_settle():
    from app.core import _Deferred, _Job, _Piece

    done = threading.Event()

    def run_batch(wavs, ctx):
        return _Deferred([lambda: (done.wait(1), "t")[1] for _ in wavs])

    core = _core(run_batch, deferred_pool_max_inflight=2, deferred_pool_workers=2)
    job = _Job(signature=(False,), context=(False, None, None, 32), pieces=2)
    pieces = [_Piece(job, np.zeros(100, np.float32), i) for i in range(2)]
    core._run_bulk(pieces)
    # One _run_bulk call is one deferred batch, so it takes one semaphore slot
    # regardless of the two pieces it carries.
    assert core._deferred_inflight == 1
    done.set()
    # Wait for both pieces to settle and release their semaphore slots.
    deadline = time.monotonic() + 2.0
    while core._deferred_inflight > 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert core._deferred_inflight == 0
    assert core._deferred_sem.acquire(timeout=0)


class _FakeSileroSession:
    def __init__(self):
        self.resets = 0

    def reset_states(self):
        self.resets += 1

    def __call__(self, window, rate):
        return np.float32(0.9)


class _CountingLock:
    """A real lock that records how many times it was acquired."""

    def __init__(self):
        self._lock = threading.Lock()
        self.acquisitions = 0

    def __enter__(self):
        self.acquisitions += 1
        return self._lock.__enter__()

    def __exit__(self, *exc):
        return self._lock.__exit__(*exc)


def test_silero_offline_calls_use_dedicated_sessions_not_the_global_lock():
    from app.vad import VadConfig, _SileroBackend

    backend = _SileroBackend(VadConfig(enabled=True, pool_size=4))
    backend._model = object()  # load() returns this without importing torch
    created: list[_FakeSileroSession] = []

    def fresh():
        session = _FakeSileroSession()
        created.append(session)
        return session

    backend._load_fresh = fresh
    backend._lock = _CountingLock()

    held: list[Any] = []
    barrier = threading.Barrier(2)

    def call():
        session = backend.acquire_session()  # pooled, never the shared model
        barrier.wait()
        held.append(session)
        backend.release_session(session)

    threads = [threading.Thread(target=call) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Two concurrent offline calls, each on its own session, no global lock.
    assert len(held) == 2
    assert held[0] is not held[1]
    assert len(created) == 2
    assert backend._lock.acquisitions == 0


def test_vad_pool_exhausted_degrades_to_energy_never_shares():
    from app.vad import StreamVAD, VadConfig, VadPoolExhausted, _SileroBackend

    backend = _SileroBackend(VadConfig(enabled=True, pool_size=2))
    backend._model = object()
    backend._load_fresh = _FakeSileroSession
    # Two sessions borrowed and held: the pool is now exhausted.
    backend.acquire_session(share_fallback=False)
    backend.acquire_session(share_fallback=False)
    # A third live stream gets exhausted, never the shared model.
    with pytest.raises(VadPoolExhausted):
        backend.acquire_session(share_fallback=False)
    # The whole-file path still gets the shared model as a last resort.
    assert backend.acquire_session(share_fallback=True) is backend._model

    vad = StreamVAD(VadConfig(enabled=True), backend=backend)
    vad.process_frame(np.ones(512, np.float32))
    assert vad._backend.backend == "energy"


def test_vad_backend_selection():
    from app.vad import VAD, VadConfig, _SileroBackend, _TenVadBackend

    assert isinstance(VAD(VadConfig(enabled=True)).stateful(), _SileroBackend)
    assert isinstance(
        VAD(VadConfig(enabled=True, backend="ten")).stateful(), _TenVadBackend
    )
    # An unknown backend falls back to Silero; energy carries no session pool.
    assert isinstance(
        VAD(VadConfig(enabled=True, backend="nonsense")).stateful(), _SileroBackend
    )
    assert VAD(VadConfig(enabled=True, backend="energy")).stateful() is None


def test_ten_vad_scores_two_frames_and_takes_max():
    from app.vad import VadConfig, _TenVadBackend

    backend = _TenVadBackend(VadConfig(enabled=True))

    class FakeTenSession:
        def __init__(self):
            self.frames = []

        def process(self, frame):
            self.frames.append(frame)
            return 0.9 if len(self.frames) == 1 else 0.2

        def reset(self):
            self.frames = []

    session = FakeTenSession()
    # A 512-sample window is two 256-sample TEN frames; the larger wins.
    assert backend._score(session, np.ones(512, np.float32)) == 0.9
    assert len(session.frames) == 2
    assert all(len(frame) == 256 for frame in session.frames)


def test_ten_vad_load_failure_names_the_package(monkeypatch):
    from app.vad import VadConfig, _TenVadBackend

    backend = _TenVadBackend(VadConfig(enabled=True))

    def missing():
        raise ImportError("No module named 'ten_vad'")

    monkeypatch.setattr(backend, "_load_fresh", missing)
    with pytest.raises(RuntimeError) as excinfo:
        backend.load()
    assert "ten-vad" in str(excinfo.value)


def test_vad_ten_failure_falls_back_to_energy_regions(monkeypatch):
    from app.vad import VAD, VadConfig

    vad = VAD(VadConfig(enabled=True, backend="ten", short_bypass_s=0.0))

    def missing():
        raise ImportError("No module named 'ten_vad'")

    monkeypatch.setattr(vad._stateful, "_load_fresh", missing)
    regions = vad.speech_regions(np.ones(SAMPLE_RATE, np.float32) * 0.5)
    # The energy fallback still cuts the loud clip, and the backend is recorded.
    assert regions
    assert vad._last_backend == "energy"


def test_stream_vad_uses_backend_score_when_present():
    from app.vad import StreamVAD, VadConfig

    class FakeStateful:
        backend = "ten"

        def __init__(self):
            self.scored = []

        def acquire_session(self, *, share_fallback=True):
            return self

        def release_session(self, session):
            pass

        def _score(self, session, window):
            self.scored.append(len(window))
            return 0.9

    shared = FakeStateful()
    vad = StreamVAD(VadConfig(enabled=True, threshold=0.5), backend=shared)
    assert vad.process_frame(np.ones(512, np.float32)) is True
    assert shared.scored == [512]


def test_websocket_cap_refuses_over_limit_before_session_created(monkeypatch):
    from app import server

    fake = FakeEngine()
    monkeypatch.setattr(server, "engine", fake)
    monkeypatch.setattr(server, "settings", replace(server.settings, max_ws_sessions=2))
    with TestClient(server.app) as client:
        server._active_websockets = 2  # pretend the cap is already reached
        try:
            with client.websocket_connect("/v1/audio/transcriptions/stream") as ws:
                msg = ws.receive_json()
                assert msg["type"] == "error"
                assert msg["error"]["code"] == "server_busy"
                # Refused before session.created: no session event arrives.
                assert "session" not in msg["type"]
        finally:
            server._active_websockets = 0


def test_ffmpeg_timeout_raises_decode_error(monkeypatch):
    from app import audio

    monkeypatch.setattr(audio.shutil, "which", lambda name: "/usr/bin/ffmpeg")

    def fake_run(*args, **kwargs):
        raise audio.subprocess.TimeoutExpired(
            cmd="ffmpeg", timeout=kwargs.get("timeout")
        )

    monkeypatch.setattr(audio.subprocess, "run", fake_run)
    with pytest.raises(audio.AudioDecodeError) as excinfo:
        audio._decode_with_ffmpeg(b"not-really-audio", timeout=0.01)
    assert "timed out" in str(excinfo.value)


def test_length_buckets_off_unless_torch_compile(monkeypatch):
    from app.config import auto_tune

    monkeypatch.setenv("DEVICE", "cuda")
    monkeypatch.delenv("LENGTH_BUCKETS", raising=False)
    monkeypatch.delenv("TORCH_COMPILE", raising=False)
    assert auto_tune(Settings.from_env()).length_buckets is None
    # Buckets only turn on when a compiled graph will consume them.
    monkeypatch.setenv("TORCH_COMPILE", "1")
    assert auto_tune(Settings.from_env()).length_buckets == (
        1.0,
        2.0,
        4.0,
        8.0,
        15.0,
        30.0,
    )


def test_pack_pads_to_batch_max_when_buckets_are_off():
    from app.core import _Job, _Piece

    core = _core(lambda w, c: [""])  # no length_buckets
    job = _Job(signature=(False,), context=(False, None, None, 32), pieces=2)
    short = _Piece(job, np.zeros(500, np.float32), 0)
    long = _Piece(job, np.zeros(25000, np.float32), 1)
    core._pack([short, long])
    # Without buckets the pieces keep their real lengths (no bucket padding).
    assert len(short.wav) == 500
    assert len(long.wav) == 25000


# --------------------------------------------------------------------------- #
# P1: GPU acceleration wrappers (compile, pinned staging, hybrid cache)
# --------------------------------------------------------------------------- #


class _FakeArr:
    """A numpy-backed stand-in for a torch tensor, just enough for staging."""

    def __init__(self, arr):
        self._arr = np.asarray(arr)

    @property
    def numel(self):
        return self._arr.size

    def __getitem__(self, idx):
        return _FakeArr(self._arr[idx])

    def __setitem__(self, idx, val):
        self._arr[idx] = val._arr if isinstance(val, _FakeArr) else np.asarray(val)

    def view(self, *shape):
        return _FakeArr(self._arr.reshape(shape))

    def zero_(self):
        self._arr[:] = 0
        return self

    def to(self, device, non_blocking=False):
        return self

    def max(self):
        return _FakeScalar(self._arr.max())


class _FakeScalar:
    def __init__(self, v):
        self._v = v

    def item(self):
        return self._v


class _FakeTorch:
    long = "long"
    float32 = "float32"

    def tensor(self, data, dtype=None):
        return _FakeArr(np.asarray(data))

    def empty(self, n, dtype=None, pin_memory=False):
        return _FakeArr(np.zeros(int(n), dtype=np.float32))

    def from_numpy(self, a):
        return _FakeArr(a)


def test_compile_model_noop_when_disabled():
    from app import accel

    sentinel = object()
    assert accel.compile_model(sentinel, False) == (sentinel, False)


def test_compile_model_noop_without_torch(monkeypatch):
    from app import accel

    monkeypatch.setattr(accel, "_torch", lambda: None)
    sentinel = object()
    assert accel.compile_model(sentinel, True) == (sentinel, False)


def test_compile_model_wraps_with_reduce_overhead(monkeypatch):
    from app import accel

    calls = {}

    class FakeTorch:
        def compile(self, model, dynamic, mode):
            calls["dynamic"] = dynamic
            calls["mode"] = mode
            return ("compiled", model)

    monkeypatch.setattr(accel, "_torch", lambda: FakeTorch())
    sentinel = object()
    assert accel.compile_model(sentinel, True) == (("compiled", sentinel), True)
    assert calls == {"dynamic": False, "mode": "reduce-overhead"}


def test_pinned_stager_pads_and_stages(monkeypatch):
    from app import accel

    monkeypatch.setattr(accel, "_torch", lambda: _FakeTorch())
    stager = accel.PinnedStager(capacity_samples=100)
    wavs = [np.array([1, 2, 3], np.float32), np.array([4], np.float32)]
    wav, lens = stager.stage(wavs, "cuda")
    # Padded to the longest piece, zeros elsewhere; lens carry the real sizes.
    assert wav._arr.shape == (2, 3)
    assert wav._arr[0].tolist() == [1, 2, 3]
    assert wav._arr[1].tolist() == [4, 0, 0]
    assert lens._arr.tolist() == [3, 1]


def test_pinned_stager_without_torch_is_disabled():
    from app import accel

    stager = accel.PinnedStager(capacity_samples=64)
    stager.ensure("cuda")
    assert not stager.enabled
    with pytest.raises(RuntimeError):
        stager.stage([np.zeros(4, np.float32)], "cuda")


def test_hybrid_cache_lifecycle():
    from app.accel import HybridEncoderCache, hybrid_cache_enabled

    assert hybrid_cache_enabled("hybrid") and hybrid_cache_enabled("full")
    assert not hybrid_cache_enabled("windowed")
    cache = HybridEncoderCache()
    assert not cache.primed
    cache.note_step()
    assert cache.steps == 1
    cache.reset()
    assert cache.steps == 0
    assert not cache.primed


def test_live_session_creates_cache_only_when_hybrid():
    from app.accel import HybridEncoderCache
    from app.engine import TranscriptionEngine

    stub = _ChunkStubAsr()
    base = replace(Settings.from_env(), stream_step_seconds=0.48, endpoint_s=100.0)

    engine = TranscriptionEngine(base)
    engine._asr = stub
    assert engine._new_live_session(left_chunks=1)._cache is None

    engine_h = TranscriptionEngine(replace(base, stream_cache="hybrid"))
    engine_h._asr = stub
    assert isinstance(
        engine_h._new_live_session(left_chunks=1)._cache, HybridEncoderCache
    )


def test_warmup_covers_buckets_and_live_shape(monkeypatch):
    from app.engine import TranscriptionEngine

    stub = _ChunkStubAsr()
    settings = replace(
        Settings.from_env(), torch_compile=True, length_buckets=(1.0, 2.0)
    )
    engine = TranscriptionEngine(settings)
    engine._asr = stub
    # Keep the core out so _submit runs inline and the count is deterministic.
    monkeypatch.setattr(engine, "_ensure_core", lambda: None)
    engine.warmup()
    # one bulk pass + one per bucket + one live-window pass
    assert len(stub.forward_calls) == 4
    # The last call is the live shape, decoded in streaming mode.
    assert stub.forward_calls[-1][1] is True


def test_warmup_skips_buckets_without_compile(monkeypatch):
    from app.engine import TranscriptionEngine

    stub = _ChunkStubAsr()
    settings = replace(Settings.from_env(), torch_compile=False)
    engine = TranscriptionEngine(settings)
    engine._asr = stub
    monkeypatch.setattr(engine, "_ensure_core", lambda: None)
    engine.warmup()
    # No compile: just the bulk pass and the live pass, no per-bucket graphs.
    assert len(stub.forward_calls) == 2


# --------------------------------------------------------------------------- #
# P2: word-level timestamps (40 ms frame floor)
# --------------------------------------------------------------------------- #


def test_unit_runs_collapses_consecutive_equal_ids():
    from app.engine import _unit_runs

    ids = np.array([2, 2, 3, 0, 0, 5], dtype=np.int64)
    assert _unit_runs(ids) == [(2, 0, 2), (3, 2, 3), (0, 3, 5), (5, 5, 6)]


def test_word_timestamps_maps_units_to_words_at_boundary():
    from app.engine import word_timestamps

    # Units: 2="▁ng", 3="uy", 4="en" spell "nguyen"; 5="▁test" starts a new word.
    decode = {2: "\u2581ng", 3: "uy", 4: "en", 5: "\u2581test"}.get
    ids = np.array([2, 2, 3, 3, 4, 0, 5, 5], dtype=np.int64)
    words = word_timestamps(ids, lambda u: decode(u[0]) if u else "")
    assert [(w.text, w.start, w.end) for w in words] == [
        ("nguyen", 0.0, 0.20),
        ("test", 0.24, 0.32),
    ]


def test_word_timestamps_treats_a_leading_space_as_a_boundary():
    from app.engine import word_timestamps

    # The checkpoint tokenizer renders the sentencepiece boundary as a space.
    decode = {2: " ng", 3: "uy", 4: "en", 5: " test"}.get
    ids = np.array([2, 2, 3, 3, 4, 0, 5, 5], dtype=np.int64)
    words = word_timestamps(ids, lambda u: decode(u[0]) if u else "")
    assert [(w.text, w.start, w.end) for w in words] == [
        ("nguyen", 0.0, 0.20),
        ("test", 0.24, 0.32),
    ]


def test_word_timestamps_drops_leading_blanks_and_trailing_silence():
    from app.engine import word_timestamps

    decode = {7: "\u2581hello"}.get
    ids = np.array([0, 0, 7, 7, 0, 0], dtype=np.int64)
    words = word_timestamps(ids, lambda u: decode(u[0]) if u else "")
    assert [(w.text, w.start, w.end) for w in words] == [("hello", 0.08, 0.16)]


def test_attach_words_adds_piece_offset_to_spans():
    from app.audio import build_segments
    from app.engine import TranscriptionEngine

    stub = _ChunkStubAsr()
    # decode_units that spells a two-word line from unit ids 2,3,4,5.
    table = {2: "\u2581ng", 3: "uy", 4: "en", 5: "\u2581test"}
    stub.decode_units = lambda ids: "".join(table.get(i, "") for i in ids)

    engine = TranscriptionEngine(Settings.from_env())
    engine._asr = stub

    segments = build_segments(["nguyen test"], [(0, 8 * 640)])
    # Per-frame argmax: frames 0-1 unit 2, 2-3 unit 3, 4 unit 4, 5 unit 5.
    ids = [2, 2, 3, 3, 4, 5]
    engine._attach_words(segments, [(0, 8 * 640)], [ids])
    words = segments[0].words
    assert [(w.text, w.start, w.end) for w in words] == [
        ("nguyen", 0.0, 0.20),
        ("test", 0.20, 0.24),
    ]


def test_verbose_json_renders_word_timestamps():
    from app.audio import Word
    from app.formats import to_verbose_json

    seg = Segment(
        text="nguyen test",
        start=0.0,
        end=0.24,
        words=[Word("nguyen", 0.0, 0.20), Word("test", 0.20, 0.24)],
    )
    payload = to_verbose_json(
        [seg], language="vi", duration=0.24, model="m", task="transcribe"
    )
    assert payload["words"] == [
        {"word": "nguyen", "start": 0.0, "end": 0.2},
        {"word": "test", "start": 0.2, "end": 0.24},
    ]


def test_merge_segments_concatenates_word_spans():
    from app.audio import Word, merge_segments_by_sentence

    a = Segment(text="nguyen", start=0.0, end=0.2, words=[Word("nguyen", 0.0, 0.2)])
    b = Segment(text="test", start=0.2, end=0.4, words=[Word("test", 0.2, 0.4)])
    merged = merge_segments_by_sentence([a, b])
    assert len(merged) == 1
    assert [(w.text, w.start, w.end) for w in merged[0].words] == [
        ("nguyen", 0.0, 0.2),
        ("test", 0.2, 0.4),
    ]


# --------------------------------------------------------------------------- #
# P2: LocalAgreement partial stabilization (monotonic-prefix property)
# --------------------------------------------------------------------------- #


def test_agreed_word_prefix():
    from app.engine import _agreed_word_prefix

    assert _agreed_word_prefix("a b c", "a b d") == "a b"
    assert _agreed_word_prefix("a", "b") == ""
    assert _agreed_word_prefix("", "a") == ""
    assert _agreed_word_prefix("a b", "a b c") == "a b"
    assert _agreed_word_prefix("a b c", "a b c") == "a b c"


def test_local_agreement_keeps_committed_words():
    stub = _ChunkStubAsr()
    _engine, session = _live_session(stub, endpoint_s=100.0)
    chunk = round(0.48 * SAMPLE_RATE)
    window = np.zeros(3 * chunk, np.float32)

    def step(text):
        return session.commit(window, [text])[1]

    # Two successive decodes agreeing commit the word.
    assert step("nguyen") == "nguyen"
    assert step("nguyen") == "nguyen"
    assert session._stable == "nguyen"
    # A flicker in the newest chunk must not retract the committed word.
    assert step("nguyeen test") == "nguyen"
    assert session._stable == "nguyen"
    # Recovery: the full text resumes and extends the stable prefix.
    assert step("nguyen test") == "nguyen test"
    assert session._stable == "nguyen"


def test_local_agreement_emitted_partial_is_monotonic():
    stub = _ChunkStubAsr()
    _engine, session = _live_session(stub, endpoint_s=100.0)
    chunk = round(0.48 * SAMPLE_RATE)
    window = np.zeros(3 * chunk, np.float32)

    stable_seen = []
    emitted = []
    for text in [
        "xin",
        "xin chao",
        "xin chao cac",
        "xin chao cac ban",
        "xin chao caa",
    ]:
        out = session.commit(window, [text])[1]
        emitted.append(out)
        stable_seen.append(session._stable)
    # The committed stable prefix only ever grows.
    for prev, cur in itertools.pairwise(stable_seen):
        assert cur.startswith(prev)
    # Every emitted partial carries the committed prefix; a flicker is withheld
    # back to it, never edited into something else.
    for out, stable in zip(emitted, stable_seen, strict=False):
        assert out.startswith(stable)
    # The flickering last step is withheld to the committed prefix.
    assert emitted[-1] == "xin chao cac"


# --------------------------------------------------------------------------- #
# P2: /v1/realtime compatibility layer
# --------------------------------------------------------------------------- #


def test_realtime_samples_decodes_base64_pcm16():
    import base64

    from app.server import _realtime_samples

    pcm = np.array([0, 16384, -16384, 32767], dtype=np.int16)
    audio = base64.b64encode(pcm.tobytes()).decode()
    samples = _realtime_samples(audio, "pcm16", SAMPLE_RATE)
    assert samples.dtype == np.float32
    assert np.allclose(samples, pcm.astype(np.float32) / 32768.0)
    # Empty and undecodable input yield an empty array, never an error.
    assert _realtime_samples("", "pcm16", SAMPLE_RATE).size == 0
    assert _realtime_samples("!!!not base64!!!", "pcm16", SAMPLE_RATE).size == 0


def test_realtime_samples_resamples_when_rate_differs():
    import base64

    from app.server import _realtime_samples

    # 480 samples at 24 kHz is 20 ms; at 16 kHz that is 320 samples.
    pcm = np.zeros(480, dtype=np.int16)
    audio = base64.b64encode(pcm.tobytes()).decode()
    samples = _realtime_samples(audio, "pcm16", 24000)
    assert abs(samples.size - 320) <= 2


def test_realtime_samples_decodes_g711():
    import base64

    from app.audio import decode_g711
    from app.server import _realtime_samples

    # The decode tables stay in [-1, 1] and the clipped extremes are exact.
    ulaw = decode_g711(bytes(range(256)), "g711_ulaw")
    assert ulaw.dtype == np.float32
    assert ulaw.min() >= -1.0 and ulaw.max() <= 1.0
    assert ulaw[0x80] == pytest.approx(1.0)  # clipped full-scale positive
    assert ulaw[0x00] == pytest.approx(-1.0)  # clipped full-scale negative
    assert ulaw[0xFF] == pytest.approx(0.0)  # the zero code
    alaw = decode_g711(bytes(range(256)), "g711_alaw")
    assert alaw.min() >= -1.0 and alaw.max() <= 1.0

    # 100 G.711 ulaw bytes at 8 kHz resample to ~200 samples at 16 kHz.
    audio = base64.b64encode(bytes(100)).decode()
    samples = _realtime_samples(audio, "g711_ulaw", 8000)
    assert abs(samples.size - 200) <= 2


def test_realtime_session_created_payload(client):
    with client.websocket_connect("/v1/realtime") as ws:
        event = ws.receive_json()
        assert event["type"] == "session.created"
        session = event["session"]
        assert session["id"].startswith("sess_")
        assert session["object"] == "realtime.transcription_session"
        assert session["model"]
        assert session["modalities"] == ["text"]
        assert session["input_audio_format"] == "pcm16"
        assert session["input_audio_sample_rate"] == 16000
        assert session["input_audio_transcription"] == {
            "model": session["model"],
            "language": "vi",
        }
        assert session["turn_detection"] == {
            "type": "server_vad",
            "threshold": 0.5,
            "prefix_padding_ms": 300,
            "silence_duration_ms": 800,
        }


def _pcm(samples):
    import base64

    return base64.b64encode(np.asarray(samples, np.int16).tobytes()).decode()


def test_realtime_session_update_flat_shape(client):
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()  # session.created
        ws.send_json(
            {
                "type": "session.update",
                "session": {
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.7,
                        "prefix_padding_ms": 400,
                        "silence_duration_ms": 500,
                    },
                    "input_audio_transcription": {"language": "en"},
                },
            }
        )
        updated = ws.receive_json()
        assert updated["type"] == "session.updated"
        session = updated["session"]
        assert session["turn_detection"] == {
            "type": "server_vad",
            "threshold": 0.7,
            "prefix_padding_ms": 400,
            "silence_duration_ms": 500,
        }
        assert session["input_audio_transcription"]["language"] == "en"
        # The change landed on this session's live stream, not on settings.
        live = client.fake_engine._live
        assert live.updates[-1]["threshold"] == 0.7
        assert live.updates[-1]["silence_duration_ms"] == 500


def test_realtime_session_update_nested_shape(client):
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()  # session.created
        ws.send_json(
            {
                "type": "session.update",
                "session": {
                    "audio": {
                        "input": {
                            "format": "g711_ulaw",
                            "transcription": {"language": "vi"},
                            "turn_detection": {
                                "type": "server_vad",
                                "silence_duration_ms": 600,
                            },
                        }
                    }
                },
            }
        )
        updated = ws.receive_json()
        assert updated["type"] == "session.updated"
        session = updated["session"]
        assert session["input_audio_format"] == "g711_ulaw"
        assert session["input_audio_sample_rate"] == 8000
        assert session["turn_detection"]["silence_duration_ms"] == 600
        # Unpinned fields keep their adaptive defaults.
        assert session["turn_detection"]["threshold"] == 0.5
        assert session["turn_detection"]["prefix_padding_ms"] == 300


def test_realtime_transcription_session_update_alias(client):
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()  # session.created
        ws.send_json(
            {
                "type": "transcription_session.update",
                "session": {"turn_detection": None},
            }
        )
        updated = ws.receive_json()
        assert updated["type"] == "session.updated"
        assert updated["session"]["turn_detection"] is None


def test_realtime_invalid_update_emits_error_and_keeps_socket(client):
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()  # session.created
        ws.send_json(
            {
                "type": "session.update",
                "session": {
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 1.5,
                    }
                },
            }
        )
        error = ws.receive_json()
        assert error["type"] == "error"
        assert error["error"]["type"] == "invalid_request_error"
        assert error["error"]["code"] == "invalid_value"
        assert error["error"]["param"] == "turn_detection.threshold"
        # The socket survives and the previous config is intact: a valid
        # update right after still works.
        ws.send_json(
            {
                "type": "session.update",
                "session": {"turn_detection": None},
            }
        )
        assert ws.receive_json()["type"] == "session.updated"


def test_realtime_compatibility_layer(client):
    with client.websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "session.created"

        ws.send_json({"type": "session.update", "session": {"modalities": ["text"]}})
        assert ws.receive_json()["type"] == "session.updated"

        # A short block is a partial: speech starts and a delta arrives.
        ws.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": _pcm(np.zeros(1600, np.int16)),
            }
        )
        started = ws.receive_json()
        delta = ws.receive_json()
        assert started["type"] == "input_audio_buffer.speech_started"
        assert started["audio_start_ms"] == 0
        assert started["item_id"].startswith("item_")
        assert delta["type"] == "conversation.item.input_audio_transcription.delta"
        assert delta["item_id"] == started["item_id"]
        # Native output contract: the model's exact text, byte for byte.
        assert delta["delta"] == "xin"

        # A full step finalises: speech stops and the transcript lands.
        ws.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": _pcm(np.zeros(7680, np.int16)),
            }
        )
        stopped = ws.receive_json()
        completed = ws.receive_json()
        assert stopped["type"] == "input_audio_buffer.speech_stopped"
        assert stopped["item_id"] == started["item_id"]
        assert (
            completed["type"] == "conversation.item.input_audio_transcription.completed"
        )
        assert completed["item_id"] == started["item_id"]
        assert completed["transcript"] == "xin chào"

        # Commit flushes the session and emits the final transcript. The first
        # utterance already finalised, so its item_id was reset: the commit
        # opens a fresh item instead of reusing the finished one.
        ws.send_json({"type": "input_audio_buffer.commit"})
        committed = ws.receive_json()
        done = ws.receive_json()
        assert committed["type"] == "input_audio_buffer.committed"
        assert committed["item_id"].startswith("item_")
        assert committed["item_id"] != started["item_id"]
        assert done["type"] == "conversation.item.input_audio_transcription.completed"
        assert done["item_id"] == committed["item_id"]
        assert done["transcript"] == "kết thúc"


def test_realtime_multi_turn_commit(client):
    # commit() must not close the stream: a second utterance on the same
    # WebSocket finalises too.
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()  # session.created
        # First turn: a partial block latches speech_started, then a full
        # step finalises the utterance.
        ws.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": _pcm(np.zeros(1600, np.int16)),
            }
        )
        ws.receive_json()  # speech_started
        ws.receive_json()  # delta
        ws.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": _pcm(np.zeros(7680, np.int16)),
            }
        )
        ws.receive_json()  # speech_stopped
        ws.receive_json()  # completed
        ws.send_json({"type": "input_audio_buffer.commit"})
        ws.receive_json()  # committed
        first = ws.receive_json()
        assert first["type"] == "conversation.item.input_audio_transcription.completed"
        assert first["transcript"] == "kết thúc"

        # Second turn on the same connection.
        ws.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": _pcm(np.zeros(1600, np.int16)),
            }
        )
        ws.receive_json()  # speech_started
        ws.receive_json()  # delta
        ws.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": _pcm(np.zeros(7680, np.int16)),
            }
        )
        ws.receive_json()  # speech_stopped
        ws.receive_json()  # completed
        ws.send_json({"type": "input_audio_buffer.commit"})
        ws.receive_json()  # committed
        second = ws.receive_json()
        assert second["type"] == "conversation.item.input_audio_transcription.completed"
        assert second["transcript"] == "kết thúc"
        assert second["item_id"] != first["item_id"]


def test_realtime_manual_turn_detection(client):
    # turn_detection: null disables auto-endpointing: trailing silence does
    # not finalise, only input_audio_buffer.commit does.
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()  # session.created
        ws.send_json({"type": "session.update", "session": {"turn_detection": None}})
        updated = ws.receive_json()
        assert updated["type"] == "session.updated"
        assert updated["session"]["turn_detection"] is None

        # Two blocks, far past the 0.8 s endpoint: still no final. The second
        # block's partial repeats the first one, so the incremental delta
        # carries nothing new and no delta event is emitted for it.
        ws.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": _pcm(np.zeros(1600, np.int16)),
            }
        )
        assert ws.receive_json()["type"] == "input_audio_buffer.speech_started"
        assert (
            ws.receive_json()["type"]
            == "conversation.item.input_audio_transcription.delta"
        )
        ws.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": _pcm(np.zeros(16000, np.int16)),
            }
        )

        ws.send_json({"type": "input_audio_buffer.commit"})
        committed = ws.receive_json()
        done = ws.receive_json()
        assert committed["type"] == "input_audio_buffer.committed"
        assert done["type"] == "conversation.item.input_audio_transcription.completed"
        assert done["transcript"] == "kết thúc"


def test_realtime_buffer_clear(client):
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()  # session.created
        ws.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": _pcm(np.zeros(1600, np.int16)),
            }
        )
        assert ws.receive_json()["type"] == "input_audio_buffer.speech_started"
        assert (
            ws.receive_json()["type"]
            == "conversation.item.input_audio_transcription.delta"
        )

        ws.send_json({"type": "input_audio_buffer.clear"})
        assert ws.receive_json()["type"] == "input_audio_buffer.cleared"

        # The cleared buffer holds no stale audio: commit finalises nothing.
        ws.send_json({"type": "input_audio_buffer.commit"})
        committed = ws.receive_json()
        done = ws.receive_json()
        assert committed["type"] == "input_audio_buffer.committed"
        assert done["type"] == "conversation.item.input_audio_transcription.completed"
        assert done["transcript"] == ""


def test_realtime_g711_session(client):
    # Negotiate G.711 ulaw at 8 kHz, then feed telephony audio: it decodes and
    # resamples off the event loop and the transcript still lands.
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()  # session.created
        ws.send_json(
            {
                "type": "session.update",
                "session": {"input_audio_format": "g711_ulaw"},
            }
        )
        updated = ws.receive_json()
        assert updated["session"]["input_audio_format"] == "g711_ulaw"
        assert updated["session"]["input_audio_sample_rate"] == 8000

        import base64

        ws.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(bytes(800)).decode(),
            }
        )
        assert ws.receive_json()["type"] == "input_audio_buffer.speech_started"
        assert (
            ws.receive_json()["type"]
            == "conversation.item.input_audio_transcription.delta"
        )
        # 800 ulaw bytes at 8 kHz are 0.1 s; the fake needs one 0.48 s step.
        ws.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(bytes(3200)).decode(),
            }
        )
        stopped = ws.receive_json()
        done = ws.receive_json()
        assert stopped["type"] == "input_audio_buffer.speech_stopped"
        assert done["type"] == "conversation.item.input_audio_transcription.completed"
        assert done["transcript"] == "xin chào"


def test_realtime_concurrent_session_isolation(client):
    # Two sessions negotiating opposite turn modes at the same time: no
    # cross-talk, and the global settings never move.
    from app import server

    before = server.settings.vad
    with (
        client.websocket_connect("/v1/realtime") as ws_a,
        client.websocket_connect("/v1/realtime") as ws_b,
    ):
        created_a = ws_a.receive_json()["session"]
        created_b = ws_b.receive_json()["session"]
        assert created_a["id"] != created_b["id"]

        ws_a.send_json({"type": "session.update", "session": {"turn_detection": None}})
        ws_b.send_json(
            {
                "type": "session.update",
                "session": {
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.7,
                        "prefix_padding_ms": 400,
                        "silence_duration_ms": 500,
                    }
                },
            }
        )
        updated_a = ws_a.receive_json()["session"]
        updated_b = ws_b.receive_json()["session"]
        assert updated_a["turn_detection"] is None
        assert updated_b["turn_detection"]["threshold"] == 0.7
        assert updated_b["turn_detection"]["silence_duration_ms"] == 500

        live_a, live_b = client.fake_engine._live_sessions[-2:]
        assert live_a.manual_commit is True
        assert live_b.manual_commit is False
        assert live_b.updates[-1]["threshold"] == 0.7
        assert live_a.updates[-1]["manual_commit"] is True
        # Audio on one session never reaches the other.
        ws_a.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": _pcm(np.zeros(1600, np.int16)),
            }
        )
        assert ws_a.receive_json()["type"] == "input_audio_buffer.speech_started"
        assert live_b.samples == []
    # The deployment settings are untouched by both negotiations.
    assert server.settings.vad.threshold == before.threshold
    assert server.settings.vad.min_silence_ms == before.min_silence_ms


def test_realtime_rejects_unknown_event(client):
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()  # session.created
        ws.send_json({"type": "response.create"})
        assert ws.receive_json()["type"] == "response.created"
        ws.send_json({"type": "mystery.event"})
        err = ws.receive_json()
        assert err["type"] == "error"
        assert "unknown realtime event" in err["error"]["message"]


# --------------------------------------------------------------------------- #
# Stage 3: algorithm fixes and adaptive upgrades
# --------------------------------------------------------------------------- #


def test_stream_vad_holds_state_in_band_and_silence_starts_at_zero():
    from types import SimpleNamespace

    from app.vad import StreamVAD, VadConfig

    config = VadConfig(enabled=True, threshold=0.5, negative_ratio=0.35)
    probs = iter([0.9, 0.4, 0.0, 0.0])
    sv = StreamVAD(config)
    sv._backend = SimpleNamespace(probabilities=lambda w: [next(probs)])
    win = np.zeros(512, np.float32)

    # Before any speech, silence_s must stay 0.0 even on quiet frames.
    quiet = StreamVAD(config)
    quiet._backend = SimpleNamespace(probabilities=lambda w: [0.0])
    quiet.process_frame(win)
    quiet.process_frame(win)
    assert quiet.silence_s == 0.0
    assert not quiet.has_speech

    assert sv.process_frame(win) is True  # 0.9 >= th_on: latch
    assert sv.has_speech and sv.silence_s == 0.0
    assert sv.process_frame(win) is True  # 0.4 inside [th_off, th_on): hold
    assert sv.silence_s == 0.0
    sv.process_frame(win)  # 0.0 < th_off: start counting
    assert sv.silence_s > 0.0


def test_noise_pad_clamps_sigma_and_zero_is_pure_zeros():
    from app.audio import _noise_pad, pad_for_decode

    assert np.all(_noise_pad(64, 0.0, 1) == 0.0)
    assert np.all(_noise_pad(64, 1e-9, 1) == 0.0)
    loud = _noise_pad(4000, 0.5, 2)
    assert loud.size == 4000
    assert float(np.max(np.abs(loud))) < 0.5 * 6

    # A tight speech-only clip must not get a loud white-noise head pad.
    speech = np.ones(8000, np.float32) * 0.5
    padded, lead = pad_for_decode(speech, 0, 8000, lead_samples=7680)
    head = padded[:lead]
    assert head.size > 0
    assert float(np.sqrt(np.mean(head.astype(np.float64) ** 2))) <= 2e-3


def test_normalize_loudness_boosts_quiet_speech_not_noise():
    from app.audio import normalize_loudness

    rng = np.random.default_rng(0)
    # Quiet bursty speech: low background plus loud bursts.
    quiet = rng.normal(0.0, 0.001, 16000).astype(np.float32)
    quiet[4000:8000] += 0.02
    before = float(np.sqrt(np.mean(quiet[4000:8000] ** 2)))
    out = normalize_loudness(quiet)
    after = float(np.sqrt(np.mean(out[4000:8000] ** 2)))
    assert after > before

    # Pure background noise is never amplified.
    noise = rng.normal(0.0, 0.005, 16000).astype(np.float32)
    assert normalize_loudness(noise) is noise

    # Already-loud audio passes through untouched.
    loud = (rng.normal(0.0, 0.2, 16000)).astype(np.float32)
    assert normalize_loudness(loud) is loud


def test_is_phantom_suppresses_noise_but_not_real_speech():
    from app.engine import _is_phantom

    # Near-silent: mostly blank argmax, low non-blank log-prob.
    lp = np.zeros((100, 4), dtype=np.float32)
    lp[:, 0] = -0.01  # blank dominates on quiet frames
    lp[:, 1] = -2.0
    lp[:, 2] = -4.0
    lp[:, 3] = -4.0
    lp[10, 0] = -2.0
    lp[10, 1] = -1.6  # two weak non-blank frames (argmax, low log-prob)
    lp[20, 0] = -2.0
    lp[20, 1] = -1.6
    assert _is_phantom(lp, 1e-4) is True
    # Real quiet speech has a healthy peak RMS and is never suppressed.
    assert _is_phantom(lp, 0.09) is False


def test_confidence_gated_lm_bos_deletion_and_spelling():
    from app.config import Settings
    from app.engine import TranscriptionEngine

    class Dec:
        def __init__(self):
            self.alpha = 1.0

        def decode(self, lp, beam_width, alpha=None, bias_words=None, **kwargs):
            # Attenuated alpha recovers the dropped opening word.
            eff = self.alpha if alpha is None else alpha
            return [5, 6, 7] if eff < 0.5 else [6, 7]

    class Asr(_ChunkStubAsr):
        def _forward(self, wavs, streaming, left_chunks):
            logits = np.zeros((1, 36, 16), dtype=np.float32)
            logits[0, 1, 5] = 1.0
            logits[0, 13, 6] = 1.0
            logits[0, 25, 7] = 1.0
            return logits, np.array([36])

    engine = TranscriptionEngine(replace(Settings.from_env(), use_lm=True))
    asr = Asr()
    asr.lm_decoder = Dec()
    engine._asr = asr
    segments = engine.transcribe(np.ones(8000, np.float32))
    # BOS deletion recovered by the attenuated-alpha retry.
    assert segments[0].text == "u5 u6 u7"

    # A spelling substitution is not a deletion: the beam result stands.
    class Dec2(Dec):
        def decode(self, lp, beam_width, alpha=None, bias_words=None, **kwargs):
            eff = self.alpha if alpha is None else alpha
            return [9] if eff >= 0.5 else [5]

    class Asr2(Asr):
        def _forward(self, wavs, streaming, left_chunks):
            logits = np.zeros((1, 36, 16), dtype=np.float32)
            logits[0, 1, 5] = 1.0
            return logits, np.array([36])

    engine2 = TranscriptionEngine(replace(Settings.from_env(), use_lm=True))
    asr2 = Asr2()
    asr2.lm_decoder = Dec2()
    engine2._asr = asr2
    assert engine2.transcribe(np.ones(8000, np.float32))[0].text == "u9"


def test_attach_words_never_negative():
    from app.engine import TranscriptionEngine

    engine = TranscriptionEngine(Settings.from_env())

    class Asr:
        def decode_units(self, ids):
            return "▁ok" if ids == [5] else ""

    engine._asr = Asr()
    seg = Segment("", 0.0, 0.0)
    engine._attach_words([seg], [(0, 8000, 3200)], [np.array([5, 5, 0, 0])])
    assert seg.words
    assert seg.words[0].start >= 0.0
    assert seg.words[0].end >= seg.words[0].start


def test_continuation_word_extends_endpoint_patience():
    stub = _ChunkStubAsr()
    _engine, session = _live_session(stub, endpoint_s=0.5)
    chunk = round(0.48 * SAMPLE_RATE)
    # Build a partial ending in a continuation word, then a quiet tail.
    session.accept(np.ones(chunk, np.float32))
    session.partial = "ok"
    session._utterance_has_speech = True
    session._last_accumulated = "ok"
    session._buf.keep_tail(0)
    session._buf.append(np.zeros(4 * chunk, np.float32))
    finals, _ = session.commit(None, [], None)
    # The continuation word holds the endpoint: no final yet at this quiet.
    assert finals == []


def test_realtime_delta_is_incremental_and_item_id_rotates(client, monkeypatch):
    from app.engine import StreamEvent

    class CumLive:
        def __init__(self, engine):
            self.engine = engine
            self._step = 0
            self.consumed_seconds = 0.0

        def accept(self, samples):
            self._step += 1
            if self._step == 1:
                return [StreamEvent("partial", "xin", 0.0, 0.0)]
            if self._step == 2:
                return [StreamEvent("partial", "xin chào", 0.0, 0.48)]
            return [StreamEvent("partial", "xin chào cả", 0.0, 0.96)]

        def commit(self):
            return "xin chào"

        def flush(self):
            return "xin chào"

        def clear(self):
            pass

        def update_config(self, **kw):
            pass

        def close(self):
            pass

    class Eng:
        is_loaded = True
        load_error = None

        def new_live_session(self, *a, **k):
            return CumLive(self)

        def close(self):
            pass

    import app.server as server

    monkeypatch.setattr(server, "engine", Eng())
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()  # session.created
        ws.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": _pcm(np.zeros(1600, np.int16)),
            }
        )
        started = ws.receive_json()  # speech_started
        first_item = started["item_id"]
        d1 = ws.receive_json()
        ws.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": _pcm(np.zeros(1600, np.int16)),
            }
        )
        d2 = ws.receive_json()
        assert d1["type"] == "conversation.item.input_audio_transcription.delta"
        assert d1["delta"] == "xin"
        # The second delta carries only the new suffix, not the whole prefix.
        assert d2["delta"] == " chào"
        assert d1["delta"] + d2["delta"] == "xin chào"
        ws.send_json({"type": "input_audio_buffer.commit"})
        ws.receive_json()  # committed
        done = ws.receive_json()
        assert done["transcript"] == "xin chào"
        # After the commit the item_id resets: the next utterance gets a fresh
        # one, so clients never merge two utterances into one item.
        ws.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": _pcm(np.zeros(1600, np.int16)),
            }
        )
        started2 = ws.receive_json()  # speech_started
        assert started2["type"] == "input_audio_buffer.speech_started"
        assert started2["item_id"] != first_item
        d3 = ws.receive_json()
        assert d3["delta"] == "xin chào cả"


# --------------------------------------------------------------------------- #
# Stage 4: architecture-specific algorithms
# --------------------------------------------------------------------------- #


def test_hybrid_cache_lifecycle_reset_and_memory_budget():
    from app.accel import (
        CONV_KV_SHAPE,
        CONV_STATE_SHAPE,
        HIDDEN_STORE_SHAPE,
        HybridEncoderCache,
    )

    cache = HybridEncoderCache()
    assert not cache.primed
    cache.conv_state = np.zeros(CONV_STATE_SHAPE, np.float32)
    cache.attn_kv = np.zeros(CONV_KV_SHAPE, np.float32)
    cache.hidden_store = np.zeros(HIDDEN_STORE_SHAPE, np.float32)
    cache.mel_tail = np.zeros(160, np.float32)
    assert cache.primed
    # FP32 budget: conv + K/V + hidden store stays under 2 MiB per session.
    assert cache.memory_bytes() <= 2 * 1024 * 1024
    cache.reset()
    assert not cache.primed
    assert cache.conv_state is None and cache.hidden_store is None
    assert cache.mel_tail is None and cache.memory_bytes() == 0


def test_cached_encoder_falls_back_on_unsupported_model():
    from app.accel import CachedGemma4Encoder

    # A fake double with no encoder stack is not cacheable.
    fake = type("M", (), {"cfg": type("C", (), {"chunk_frames": 12})()})()
    assert CachedGemma4Encoder(fake).supported is False
    # An encoder with the wrong layer count is not cacheable either.
    bad = type("M", (), {"encoder": type("E", (), {"layers": [1, 2]})()})()
    assert CachedGemma4Encoder(bad).supported is False


def test_fast_decoder_blank_skipping_and_bias():
    import sys
    import types

    from app.decoder import FastKenLMDecoder, extract_bias_words

    class _State:
        pass

    class _Model:
        def BeginSentenceWrite(self, s):
            pass

        def BaseScore(self, state, word, out):
            return -1.0

    kenlm = types.SimpleNamespace(State=_State, Model=_Model)
    old = sys.modules.get("kenlm")
    sys.modules["kenlm"] = kenlm
    try:
        base = type(
            "B",
            (),
            {
                "lm": _Model(),
                "pieces": ["<blank>", "<unk>", "▁ok", "▁cho"],
                "unigrams": {"ok", "cho"},
                "prefixes": {"o", "ok", "c", "ch", "cho"},
                "blank": 0,
                "unk_offset": -10.0,
                "alpha": 0.3,
                "beta": 1.0,
            },
        )()
        dec = FastKenLMDecoder(base)
        assert dec.fast is True
        # An all-blank frame collapses to the empty prefix.
        blank_lp = np.array([[0.0, -5.0, -5.0, -5.0]] * 5, dtype=np.float32)
        assert dec.decode(blank_lp, beam_width=4) == []
        # Bias words are extracted, lowercased, punctuation-stripped, capped.
        assert extract_bias_words("VieGem, GPUStack! học phí") == frozenset(
            {"viegem", "gpustack", "học", "phí"}
        )
        assert extract_bias_words(None) == frozenset()
        assert (
            extract_bias_words(" ".join(f"w{i}" for i in range(400))).__len__() == 256
        )
        # Decoding never mutates the shared base decoder.
        lp = np.array([[0.0, -4.0, -1.0, -4.0], [-4.0, -4.0, -4.0, -0.5]], np.float32)
        dec.decode(lp, beam_width=4, bias_words=frozenset({"ok"}))
        assert base.alpha == 0.3 and base.beta == 1.0
        assert not hasattr(base, "bias_words")
    finally:
        if old is None:
            sys.modules.pop("kenlm", None)
        else:
            sys.modules["kenlm"] = old


def test_different_prompts_coalesce_into_one_forward():
    from app.config import Settings
    from app.engine import TranscriptionEngine

    stub = _ChunkStubAsr()
    engine = TranscriptionEngine(replace(Settings.from_env(), use_lm=False))
    engine._asr = stub
    # Two requests with different prompts, same decode signature, queued before
    # the core dispatches: the GPU forward runs once over both pieces. Bias
    # lives only in the per-piece CPU decode, never in the signature.
    stub.forward_calls.clear()
    stub.run_calls.clear()
    wav = np.ones(8000, np.float32)
    s1, _ = engine.transcribe_job(wav, prompt="ok")
    s2, _ = engine.transcribe_job(wav, prompt="cho phí")
    s1.result()
    s2.result()
    # One batched greedy run carrying both pieces (len(wavs) == 2 in one call).
    assert any(count == 2 for count, _streaming, _left in stub.run_calls)


def test_adaptive_controller_shrinks_and_grows():
    from app.adaptive import AdaptiveBatchController, BatchObservation

    ctl = AdaptiveBatchController(
        window_ms=20.0,
        microbatch_max_wait_ms=20.0,
        subbatch_seconds=30.0,
        sample_rate=16000,
    )
    full_subbatch = 30 * 16000
    # Contention: a queued piece and live steps shrink the fair-share subbatch
    # budget so long bulk files preempt more often for live microphones.
    ctl.observe(BatchObservation(0.05, 0.2, 1.0, queued_pieces=3, active_live_steps=2))
    assert ctl.effective_subbatch_samples < full_subbatch
    # Idle: queued == 0 and no live steps grow the subbatch back to the
    # configured value (the grow branch runs, proving no dead-code bug).
    for _ in range(5):
        ctl.observe(
            BatchObservation(0.0, 0.05, 1.0, queued_pieces=0, active_live_steps=0)
        )
    assert ctl.effective_subbatch_samples == full_subbatch
    # The gather window shrinks toward the 2 ms floor when idle and expands
    # back toward max_wait under contention.
    for _ in range(5):
        ctl.observe(
            BatchObservation(0.0, 0.05, 1.0, queued_pieces=0, active_live_steps=0)
        )
    assert ctl.effective_window_ms == 2.0
    ctl.observe(BatchObservation(0.05, 0.2, 1.0, queued_pieces=3, active_live_steps=0))
    assert ctl.effective_window_ms > 2.0
    snap = ctl.snapshot()
    assert snap["window_pinned"] is False
    assert snap["effective_window_ms"] == ctl.effective_window_ms


def test_circuit_breaker_opens_and_half_open_heals():
    from app.core import EngineCore

    calls = {"n": 0}

    def run_batch(wavs, context):
        calls["n"] += 1
        if calls["n"] <= 3:
            raise RuntimeError("cuda OOM")
        return ["ok"] * len(wavs)

    core = EngineCore(
        run_batch,
        sample_rate=16000,
        window_ms=0.0,
        max_requests=4,
        batch_seconds=30.0,
        circuit_threshold=3,
        circuit_cooldown=0.0,
    )
    core.start()
    try:
        # Two failures stay closed; the third opens the circuit. Each failing
        # submit surfaces the model's RuntimeError through result().
        for _ in range(2):
            with pytest.raises(RuntimeError):
                core.submit_bulk([np.zeros(1600, np.float32)], (False, None, 1, 32))
        assert not core._breaker.open
        with pytest.raises(RuntimeError):
            core.submit_bulk([np.zeros(1600, np.float32)], (False, None, 1, 32))
        assert core._breaker.open and core._breaker.consecutive_failures == 3
        # With cooldown 0 the next submit is the half-open probe; success heals.
        out = core.submit_bulk([np.zeros(1600, np.float32)], (False, None, 1, 32))
        assert out == ["ok"]
        assert not core._breaker.open and core._breaker.consecutive_failures == 0
    finally:
        core.stop(drain_seconds=0.0)
    stats = core.stats()
    assert stats["circuit_open"] is False


def test_word_timestamps_causal_delay_stays_bounded():
    from app.engine import TranscriptionEngine

    engine = TranscriptionEngine(Settings.from_env())

    class Asr:
        def decode_units(self, ids):
            return "▁ok" if ids == [5] else ""

    engine._asr = Asr()
    seg = Segment("", 0.0, 0.0)
    # A word at frame 0 of a piece with a 3200-sample lead-in: the causal-delay
    # shift pulls it back one frame but the clamp keeps it at the piece start.
    engine._attach_words([seg], [(0, 8000, 3200)], [np.array([5, 5, 0, 0])])
    assert seg.words
    assert seg.words[0].start >= 0.0
    assert seg.words[0].end >= seg.words[0].start


def test_confidence_stats_reach_segments_and_verbose_json():
    from app.config import Settings
    from app.engine import TranscriptionEngine

    class StatsAsr:
        """A batch-aware double whose forward emits known frame logits.

        Frame 0 is blank (argmax 0); every later frame peaks at logit 2.0 on
        unit 5. So the greedy avg_logprob is exactly 2.0 and no_speech_prob is
        the single blank frame's fraction.
        """

        device = "cpu"
        lm_decoder = None
        model = type("M", (), {"cfg": type("C", (), {"chunk_frames": 12})})()

        def _forward(self, wavs, streaming, left_chunks):
            n = len(wavs)
            T, V = 25, 8
            logits = np.zeros((n, T, V), dtype=np.float32)
            logits[:, 1:, 5] = 2.0
            return logits, np.array([T] * n)

        def _run(self, wavs, streaming, left_chunks, decoder, beam_width):
            return ["alo call"] * len(wavs)

        def decode_units(self, ids):
            return "alo call"

    # Greedy (no LM) branch: stats come from the extra forward the batch runner
    # makes because asr._run hides its logits.
    engine = TranscriptionEngine(replace(Settings.from_env(), use_lm=False))
    engine._asr = StatsAsr()
    segments = engine.transcribe(np.ones(8000, np.float32))
    assert segments
    seg = segments[0]
    assert seg.avg_logprob == pytest.approx(2.0, abs=1e-3)
    assert seg.no_speech_prob is not None
    assert 0.0 < seg.no_speech_prob < 0.5

    # verbose_json renders the real values, not the 0.0 fallback.
    from app.formats import to_verbose_json

    payload = to_verbose_json(segments, language="vi", duration=0.5, model="m")
    assert payload["segments"][0]["avg_logprob"] == pytest.approx(2.0, abs=1e-3)
    assert payload["segments"][0]["no_speech_prob"] > 0.0

    # LM branch: stats come from the log_probs the model thread already has.
    class Dec:
        alpha = 0.3
        beta = 1.0

        def decode(self, lp, beam_width, **kwargs):
            return [5]

    class LmAsr(StatsAsr):
        lm_decoder = Dec()

    engine_lm = TranscriptionEngine(replace(Settings.from_env(), use_lm=True))
    engine_lm._asr = LmAsr()
    segs_lm = engine_lm.transcribe(np.ones(8000, np.float32))
    assert segs_lm[0].avg_logprob == pytest.approx(2.0, abs=1e-3)
    assert segs_lm[0].no_speech_prob is not None


def test_vad_keeps_quiet_alo_and_drops_silence_blip():
    from app.vad import VAD_WINDOW_SAMPLES, VadConfig, _probs_to_regions

    config = VadConfig()
    n_win = 20
    total = n_win * VAD_WINDOW_SAMPLES

    # A quiet piece: 18 background windows at 1.2e-8 and a real 2-window "alo"
    # at 3e-8 with Silero probs 0.68/0.53. The median-of-quiet-half floor is
    # 1.2e-8, so the old ``seg_peak <= floor * 4`` gate dropped this real burst;
    # the background-percentile gate keeps it.
    energies = np.full(n_win, 1.2e-8, dtype=np.float64)
    energies[9] = energies[10] = 3e-8
    probs = np.full(n_win, 0.1, dtype=np.float64)
    probs[9], probs[10] = 0.68, 0.53
    regions = _probs_to_regions(probs, config, total, energies)
    assert regions, "the quiet 2-window 'alo' must survive the click gate"
    lo, hi = regions[0]
    assert lo <= 9 * VAD_WINDOW_SAMPLES
    assert hi >= 11 * VAD_WINDOW_SAMPLES

    # A pure-silence blip (peak at the background level) is still rejected.
    energies2 = np.full(n_win, 1.2e-8, dtype=np.float64)
    probs2 = np.full(n_win, 0.1, dtype=np.float64)
    probs2[5] = probs2[6] = 0.9
    assert _probs_to_regions(probs2, config, total, energies2) == []
