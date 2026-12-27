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
#: One encoder chunk (0.48 s). A piece that starts at the head of the file is
#: given this much silence in front, so its first syllable sits in a chunk that
#: has a left neighbour instead of running off the file edge. This is the
#: vLLM "pad multimodal input to a defined context" idea applied to a CTC clip.
HEAD_LEAD_IN_SAMPLES = 7680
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


def pad_for_decode(wav: np.ndarray, start: int, end: int) -> np.ndarray:
    """Pad one piece so the encoder sees a defined, frame-aligned context.

    This is the decode boundary, kept out of :func:`split_with_offsets` so the
    cutter stays in lockstep with ``quan_transcribe.audio.split_quiet``. Three
    things happen, learned from how vLLM pads multimodal inputs and from
    ``features.py``'s mel mask:

    * short pieces reach ``MIN_PADDED_SECONDS`` (front for a head piece, back
      otherwise), so the conv halo has audio around the fragment;
    * a head piece gets ``HEAD_LEAD_IN_SAMPLES`` of silence in front, so its
      first syllable lands in a chunk with a left neighbour instead of at the
      file edge, where the encoder's chunked attention and convs have no
      history;
    * every piece gains one whole mel frame of tail silence and is rounded up
      to the mel hop, because the decoder masks any mel frame whose end passes
      the real length — without this a short file's last syllable is cut.

    ``start``/``end`` are the piece's original span; the caller keeps them for
    timestamps, so the added silence never shifts a reported time.
    """
    wav = np.asarray(wav, dtype=np.float32)
    minimum = int(MIN_PADDED_SECONDS * SAMPLE_RATE)
    if len(wav) < minimum:
        pad = minimum - len(wav)
        if start == 0:
            wav = np.concatenate([np.zeros(pad, dtype=np.float32), wav])
        else:
            wav = np.concatenate([wav, np.zeros(pad, dtype=np.float32)])

    if start == 0:
        need = HEAD_LEAD_IN_SAMPLES + (end - start)
        if len(wav) < need:
            wav = np.concatenate([np.zeros(need - len(wav), dtype=np.float32), wav])

    wav = np.concatenate([wav, np.zeros(MEL_FRAME_SAMPLES, dtype=np.float32)])
    overflow = len(wav) % MEL_HOP_SAMPLES
    if overflow:
        wav = np.concatenate(
            [wav, np.zeros(MEL_HOP_SAMPLES - overflow, dtype=np.float32)]
        )
    return wav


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
    """Zip decoded texts with ``split_with_offsets`` offsets into segments."""
    segments = []
    for text, (start, end) in zip(texts, offsets, strict=False):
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
