"""Audio decoding, resampling and sentence-aware splitting.

The split logic mirrors ``quan_transcribe.audio.split_quiet`` cut-for-cut so the
segments reported by the API line up with the pieces the model actually decoded,
but this version also returns sample offsets so we can build timestamps.

Sentence merging lives here too, next to the splitter that produced the pieces:
merging moves text between segments at non-pause boundaries, and the rule
(no merge across a terminal punctuation mark, no merge across a 0.5 s gap, no
merge across two speakers) belongs to the same cut-point contract as the split.
"""

from __future__ import annotations

import io
import logging
import shutil
import subprocess
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
MIN_PIECE_SECONDS = 0.1
#: Pieces shorter than this are zero-padded up to it before decoding, so the
#: encoder never sees a fragment too short for its conv halo. The reported
#: timestamps keep the original span.
MIN_PADDED_SECONDS = 1.0
#: Mel geometry, copied from ``quan_transcribe/features.py`` (LogMel): a 320
#: sample (20 ms) analysis frame every 160 samples (10 ms). The decoder masks
#: any mel frame whose end passes the real length, so a piece whose length is
#: not a whole number of frames loses its last partial frame.
MEL_FRAME_SAMPLES = 320
MEL_HOP_SAMPLES = 160
#: One encoder chunk (0.48 s). The default lead-in a piece is given in front so
#: its first syllable sits in a chunk that has a left neighbour instead of
#: running off the file edge. The engine overrides this per checkpoint from its
#: own ``config.json`` (``chunk_frames / frame_rate``), so this constant is only
#: the fallback for a checkpoint whose geometry cannot be read.
HEAD_LEAD_IN_SAMPLES = 7680
#: Frame size used to measure a piece's own noise level and leading silence.
#: 20 ms matches the mel analysis frame, so the two agree on where speech is.
_ANALYSIS_FRAME_SAMPLES = 320
#: A gap smaller than this between two pieces is not a real pause, so the
#: sentence merger may join them.
MERGE_MAX_GAP_S = 0.5
#: Characters that end a sentence; a boundary after one of these is kept.
TERMINAL_PUNCTUATION = ".?!…:;"


class AudioDecodeError(ValueError):
    """Raised when the uploaded bytes are not decodable audio."""


@dataclass
class Word:
    """One word's span in the source audio, at the encoder's 40 ms frame floor.

    Word timestamps are metadata only: they never edit ``Segment.text``. A word
    starts at the first unit's frame and ends at the last unit's frame, so the
    granularity is one encoder frame (40 ms), the floor a single CTC pass gives.
    """

    text: str
    start: float
    end: float


@dataclass
class Segment:
    """One decoded piece of audio with its position in the source file.

    ``speaker`` is diarization metadata only: it never edits ``text``. ``words``
    is optional word-level timing metadata, empty unless word timestamps were
    requested; it also never edits ``text``.
    """

    text: str
    start: float
    end: float
    speaker: str | None = field(default=None)
    words: list[Word] = field(default_factory=list)
    #: Mean log-prob over the piece's non-blank argmax frames, when logits are
    #: available. Metadata only; rendered in ``verbose_json`` when present.
    avg_logprob: float | None = field(default=None)
    #: Fraction of blank argmax frames (near-speech confidence), metadata only.
    no_speech_prob: float | None = field(default=None)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return np.asarray(x, dtype=np.float32)
    try:
        import soxr

        return soxr.resample(np.asarray(x, dtype=np.float32), sr_in, sr_out).astype(
            np.float32
        )
    except ImportError:  # pragma: no cover - soxr ships with quan-transcribe
        logger.warning("soxr is unavailable; falling back to linear resampling")
        n_out = round(len(x) * sr_out / sr_in)
        if n_out <= 0:
            return np.zeros(0, dtype=np.float32)
        t_in = np.arange(len(x), dtype=np.float64)
        t_out = np.linspace(0.0, len(x) - 1, n_out) if len(x) > 1 else np.zeros(1)
        return np.interp(t_out, t_in, np.asarray(x, dtype=np.float64)).astype(
            np.float32
        )


def to_16k_mono(x: np.ndarray, sr: int) -> np.ndarray:
    """Down-mix to mono and resample to 16 kHz, matching the model's pipeline."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        # soundfile returns (samples, channels); also accept (channels, samples).
        x = x.mean(1) if x.shape[0] >= x.shape[1] else x.mean(0)
    elif x.ndim > 2:
        x = x.reshape(x.shape[0], -1).mean(1)
    return _resample(x, int(sr), SAMPLE_RATE)


def _build_ulaw_table() -> np.ndarray:
    """ITU G.711 mu-law decode table: byte value -> float32 in [-1, 1]."""
    table = np.empty(256, dtype=np.float32)
    for i in range(256):
        u = ~i & 0xFF
        sign = -1.0 if u & 0x80 else 1.0
        exponent = (u >> 4) & 0x07
        mantissa = u & 0x0F
        value = (((mantissa << 4) + 33) << exponent) - 33
        table[i] = sign * value / 32768.0
    return np.clip(table, -1.0, 1.0)


def _build_alaw_table() -> np.ndarray:
    """ITU G.711 A-law decode table: byte value -> float32 in [-1, 1]."""
    table = np.empty(256, dtype=np.float32)
    for i in range(256):
        a = i ^ 0x55
        sign = -1.0 if a & 0x80 else 1.0
        exponent = (a >> 4) & 0x07
        mantissa = a & 0x0F
        if exponent == 0:
            value = (mantissa << 4) + 8
        else:
            value = ((mantissa << 4) + 0x108) << (exponent - 1)
        table[i] = sign * value / 32768.0
    return np.clip(table, -1.0, 1.0)


#: One-time decode tables for the two G.711 compandings (8 kHz telephony).
ULAW_TABLE = _build_ulaw_table()
ALAW_TABLE = _build_alaw_table()


def decode_g711(raw: bytes, kind: str) -> np.ndarray:
    """Decode G.711 mu-law or A-law bytes to float32 samples in [-1, 1].

    ``kind`` is ``"g711_ulaw"`` or ``"g711_alaw"``. The result is at the
    companded rate (8 kHz); the caller resamples with :func:`to_16k_mono`.
    """
    data = np.frombuffer(raw, dtype=np.uint8)
    table = ULAW_TABLE if kind == "g711_ulaw" else ALAW_TABLE
    return table[data]


def _decode_with_ffmpeg(data: bytes, timeout: float = 60.0) -> tuple[np.ndarray, int]:
    """Decode anything ffmpeg understands (m4a, webm/opus, ...) to raw f32le.

    ``timeout`` bounds the subprocess: a malformed or pathological file that
    would otherwise hang a threadpool thread forever is killed and surfaced as
    :class:`AudioDecodeError`, which the API layer maps to HTTP 400.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioDecodeError(
            "unsupported audio container and ffmpeg is not installed in the image"
        )
    try:
        proc = subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-vn",
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "pipe:1",
            ],
            input=data,
            capture_output=True,
            check=False,  # the return code is inspected below
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        # subprocess.run kills the child on timeout; surface it as a decode
        # error so the request fails fast instead of holding the thread.
        raise AudioDecodeError(
            f"ffmpeg timed out after {timeout:.0f}s; the file may be malformed"
        ) from exc
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise AudioDecodeError(
            "ffmpeg could not decode the audio" + (f": {detail[-1]}" if detail else "")
        )
    samples = np.frombuffer(proc.stdout, dtype="<f4")
    if samples.size == 0:
        raise AudioDecodeError("decoded audio is empty")
    return samples.astype(np.float32), SAMPLE_RATE


def decode_audio_bytes(data: bytes, timeout: float = 60.0) -> tuple[np.ndarray, int]:
    """Decode uploaded bytes into ``(mono float32, sample_rate)``.

    libsndfile (through soundfile) covers wav/flac/ogg/mp3. Anything else — most
    importantly m4a and webm/opus, which browsers produce — goes to ffmpeg,
    bounded by ``timeout`` seconds.
    """
    if not data:
        raise AudioDecodeError("the uploaded file is empty")

    try:
        import soundfile as sf

        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as exc:  # any libsndfile failure means "try ffmpeg"
        logger.debug("soundfile could not decode the upload: %s", exc)
        return _decode_with_ffmpeg(data, timeout)

    if x.size == 0:
        raise AudioDecodeError("the uploaded file contains no audio samples")
    return x, int(sr)


def _split_range(
    x: np.ndarray, start: int, end: int, span: int, search: int, win: int
) -> list[tuple[np.ndarray, int, int]]:
    """Cut ``x[start:end]`` into pieces of at most ``span`` samples.

    This is the exact ``quan_transcribe.audio.split_quiet`` rule, applied to a
    sub-range instead of the whole waveform so VAD regions can be split
    independently.
    """
    out: list[tuple[np.ndarray, int, int]] = []
    pos = start
    while end - pos > span:
        lo, hi = pos + span - search, pos + span
        energy = np.convolve(x[lo:hi] ** 2, np.ones(win), mode="valid")
        cut = lo + int(np.argmin(energy)) + win // 2
        out.append((x[pos:cut], pos, cut))
        pos = cut
    out.append((x[pos:end], pos, end))
    return out


def estimate_noise_sigma(wav: np.ndarray) -> float:
    """The piece's own background noise level, as a standard deviation.

    Measured from the quietest quarter of the piece's 20 ms frames: their median
    RMS is the noise floor. A piece that is all speech still gets a floor from
    its quietest moments, and a fully digital-silent piece returns ~0, so the
    lead-in pad it receives is silent too instead of injecting hiss.
    """
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        return 0.0
    n_frames = max(1, wav.size // _ANALYSIS_FRAME_SAMPLES)
    frames = wav[: n_frames * _ANALYSIS_FRAME_SAMPLES].reshape(n_frames, -1)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    quiet = np.sort(rms)[: max(1, n_frames // 4)]
    return float(np.median(quiet))


def normalize_loudness(
    wav: np.ndarray, *, target_rms: float = 0.05, max_gain_db: float = 15.0
) -> np.ndarray:
    """Adaptive input loudness normalization for quiet recordings.

    Measures the active-speech RMS (the 80th percentile of 20 ms frame RMS,
    ignoring pure silence) and the piece's noise floor. Returns the clip
    untouched when it is empty, already loud enough, or pure background noise
    (active RMS below ``2.5 * sigma``) — never amplify room noise. Otherwise
    applies a capped gain (``max_gain_db``) and soft-limits peaks above 0.95 so
    the boost never clips. This rescues low-gain / AGC soft-onset recordings
    without touching normal-volume audio.
    """
    wav = np.asarray(wav, dtype=np.float32)
    if wav.size == 0:
        return wav
    n_frames = max(1, wav.size // _ANALYSIS_FRAME_SAMPLES)
    frames = wav[: n_frames * _ANALYSIS_FRAME_SAMPLES].reshape(n_frames, -1)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    active = float(np.percentile(rms, 80))
    sigma = estimate_noise_sigma(wav)
    if active <= 0.0 or active >= target_rms:
        return wav
    if active < max(sigma * 2.5, 1e-4):
        # Pure background noise: amplifying it would only make the hiss louder.
        return wav
    gain = min(target_rms / active, 10 ** (max_gain_db / 20.0))
    out = (wav * gain).astype(np.float32)
    knee = 0.95
    mag = np.abs(out)
    over = mag > knee
    if over.any():
        out[over] = np.sign(out[over]) * (
            knee + np.tanh(mag[over] - knee) * (1.0 - knee)
        )
    return out


def leading_silence_samples(wav: np.ndarray) -> int:
    """How many samples of natural silence open the piece.

    Speech starts at the first 20 ms frame whose energy rises above the piece's
    own noise floor by a clear margin. A piece that opens straight into speech
    returns 0; one that opens with a pause returns the pause length. This is the
    left context the encoder already has, so the lead-in only pads the rest.
    """
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        return 0
    n_frames = max(1, wav.size // _ANALYSIS_FRAME_SAMPLES)
    frames = wav[: n_frames * _ANALYSIS_FRAME_SAMPLES].reshape(n_frames, -1)
    energy = np.mean(frames.astype(np.float64) ** 2, axis=1)
    floor = min(float(np.median(np.sort(energy)[: max(1, n_frames // 2)])), 1e-4)
    threshold = max(floor * 4.0, 1e-6)
    loud = np.flatnonzero(energy >= threshold)
    if loud.size == 0:
        return 0
    return int(loud[0]) * _ANALYSIS_FRAME_SAMPLES


def _noise_pad(n: int, sigma: float, seed: int) -> np.ndarray:
    """``n`` samples of background noise matched to ``sigma``.

    A zero step between the pad and the piece's own silence is a discontinuity
    the encoder's conv halo reads as a click. Filling the lead-in with the
    piece's measured noise level keeps the boundary continuous. The seed makes
    the pad deterministic for a given piece, so tests and parity runs repeat.

    A digital-silent piece (``sigma < 1e-6``) gets pure zeros: injecting even a
    whisper of hiss would turn silence into noise the decoder might read as
    speech. Otherwise the pad is Gaussian noise at ``sigma`` with a short 10 ms
    fade-in so the boundary into the piece is smooth.
    """
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    if sigma < 1e-6:
        return np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(seed & 0xFFFFFFFF)
    pad = rng.normal(0.0, sigma, n).astype(np.float32)
    fade = min(n, round(0.01 * SAMPLE_RATE))
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        pad[:fade] *= ramp
    return pad


def pad_for_decode(
    wav: np.ndarray, start: int, end: int, lead_samples: int = HEAD_LEAD_IN_SAMPLES
) -> tuple[np.ndarray, int]:
    """Pad one piece so the encoder sees a defined, frame-aligned context.

    This is the decode boundary, kept out of :func:`split_with_offsets` so the
    cutter stays in lockstep with ``quan_transcribe.audio.split_quiet``. It
    returns ``(padded, lead_added)``, where ``lead_added`` is how many samples
    were prepended; the caller subtracts that from word timestamps so a word's
    reported time stays in the source timeline.

    Four things happen, learned from how vLLM pads multimodal inputs and from
    ``features.py``'s mel mask:

    * **adaptive lead-in**: every independent piece — head (``start == 0``) or
      after a VAD cut (``start > 0``) — gets enough left context to fill one
      encoder chunk. The piece's own leading silence counts toward it, so only
      the missing part is padded, and the pad is the piece's measured noise, not
      zeros, so there is no zero step at the boundary;
    * short pieces reach ``MIN_PADDED_SECONDS`` so the conv halo has audio
      around the fragment;
    * every piece gains one whole mel frame of tail silence and is rounded up
      to the mel hop, because the decoder masks any mel frame whose end passes
      the real length — without this a short file's last syllable is cut.

    ``start``/``end`` are the piece's original span; the caller keeps them for
    timestamps, so the added silence never shifts a reported time.
    """
    wav = np.asarray(wav, dtype=np.float32)
    minimum = int(MIN_PADDED_SECONDS * SAMPLE_RATE)
    # Clamp the pad sigma: a tight speech-only clip's quietest quarter is still
    # speech (~0.03-0.05 RMS), and padding the head with that much white noise
    # would drown the opening. Real ambient noise never exceeds ~1e-3 (-60
    # dBFS); anything above it is speech, not background.
    sigma = min(estimate_noise_sigma(wav), 1e-3)
    natural = leading_silence_samples(wav)
    seed = (start * 1000003 + end) & 0xFFFFFFFF

    # Adaptive lead-in: fill one encoder chunk of left context, minus whatever
    # natural silence the piece already opens with.
    front = max(0, lead_samples - natural)
    # Short-piece floor: a fragment under MIN_PADDED_SECONDS still needs audio
    # around it. A head piece is padded in front (joining the lead-in); any
    # other piece is padded behind, where the next piece's lead-in does not help.
    if len(wav) + front < minimum:
        if start == 0:
            front += minimum - (len(wav) + front)
        else:
            wav = np.concatenate([wav, np.zeros(minimum - len(wav), dtype=np.float32)])

    if front:
        wav = np.concatenate([_noise_pad(front, sigma, seed), wav])
    lead_added = front

    wav = np.concatenate([wav, np.zeros(MEL_FRAME_SAMPLES, dtype=np.float32)])
    overflow = len(wav) % MEL_HOP_SAMPLES
    if overflow:
        wav = np.concatenate(
            [wav, np.zeros(MEL_HOP_SAMPLES - overflow, dtype=np.float32)]
        )
    return wav, lead_added


def split_with_offsets(
    x: np.ndarray,
    chunk_s: float,
    search_s: float = 5.0,
    regions: list[tuple[int, int]] | None = None,
) -> list[tuple[np.ndarray, int, int]]:
    """Cut ``x`` into pieces of at most ``chunk_s`` at the quietest nearby point.

    Returns ``(samples, start_index, end_index)`` triples. With no ``regions``
    the cut points are identical to ``quan_transcribe.audio.split_quiet`` and
    the pieces tile the whole waveform losslessly, so this function stays a
    pure cutter. Decode-time padding (the encoder's context halo) is applied
    separately by :func:`pad_for_decode`, never here, so cut points stay in
    lockstep with the reference splitter.

    ``regions`` restricts — and splits — the work to those ``(start, end)``
    sample ranges. A VAD passes the speech ranges it found so silence between
    them is never cut up or decoded. Each region is split independently, so the
    sub-pieces of one region never span into another.
    """
    x = np.asarray(x, dtype=np.float32)
    span = int(chunk_s * SAMPLE_RATE)
    if span <= 0:
        raise ValueError("chunk_s must be positive")

    if regions is None:
        regions = [(0, len(x))]
    win = int(0.05 * SAMPLE_RATE)
    # Never search back further than the span itself: for a very small span a
    # 5 s search would reach before the range start.
    search = min(int(search_s * SAMPLE_RATE), span - win)

    pieces: list[tuple[np.ndarray, int, int]] = []
    for start, end in regions:
        start = max(0, int(start))
        end = min(len(x), int(end))
        if end - start <= 0:
            continue
        pieces.extend(_split_range(x, start, end, span, search, win))

    minimum = int(MIN_PIECE_SECONDS * SAMPLE_RATE)
    return [p for p in pieces if len(p[0]) > minimum]


def build_segments(texts: list[str], offsets: list[tuple[int, int]]) -> list[Segment]:
    """Zip decoded texts with ``split_with_offsets`` offsets into segments.

    ``offsets`` entries are ``(start, end)`` or ``(start, end, lead)``; the
    optional third element is the lead-in padding ``pad_for_decode`` prepended,
    which only word timestamps care about, so segment spans ignore it.
    """
    segments = []
    for text, offset in zip(texts, offsets, strict=False):
        start, end = offset[0], offset[1]
        start_s = start / SAMPLE_RATE
        end_s = end / SAMPLE_RATE
        segments.append(Segment(text=(text or "").strip(), start=start_s, end=end_s))
    return segments


def merge_segments_by_sentence(segments: list[Segment]) -> list[Segment]:
    """Join adjacent pieces whose boundary is not a real pause.

    The model splits long audio on energy, not on semantics, so a 90 s file can
    become three pieces with a mid-sentence boundary. When both sides of a
    boundary lack terminal punctuation and the gap is under ``MERGE_MAX_GAP_S``
    we report a single segment instead. Merging moves text between segments; it
    never edits characters, and it never merges across two different speakers.
    """
    merged: list[Segment] = []
    for segment in segments:
        if merged and _continues(merged[-1], segment):
            previous = merged.pop()
            merged.append(
                Segment(
                    text=f"{previous.text} {segment.text}".strip(),
                    start=previous.start,
                    end=segment.end,
                    speaker=previous.speaker,
                    # Word spans are absolute, so merging just concatenates.
                    words=[*previous.words, *segment.words],
                )
            )
        else:
            merged.append(segment)
    return merged


def _continues(previous: Segment, current: Segment) -> bool:
    if not previous.text or not current.text:
        return False
    if (
        previous.speaker is not None
        and current.speaker is not None
        and previous.speaker != current.speaker
    ):
        return False
    if previous.text[-1] in TERMINAL_PUNCTUATION:
        return False
    # A long silence between pieces is a real boundary even without punctuation.
    return (current.start - previous.end) < MERGE_MAX_GAP_S


def splice_segments(head: Segment, tail: Segment, text: str) -> Segment:
    """Merge two temporally adjacent segments into one carrying ``text``."""
    return Segment(text=text, start=head.start, end=tail.end)
