"""Model-owning wrapper around ``quan_transcribe``.

Two properties drive the design:

* **Loading is slow and expensive.** The weights plus Google's
  ``google/embeddinggemma-2`` audio tower must be downloaded and read once, then
  kept resident. Loading happens behind a lock, so a burst of concurrent
  requests triggers exactly one load.
* **The model is not re-entrant here.** Decoding is a plain forward pass, but it
  mutates shared buffers, so exactly one thread may touch the model at a time.
  Rather than a lock held for a whole decode, all access goes through
  :class:`~app.core.EngineCore`: a dedicated model thread with a priority,
  coalescing scheduler and bounded queues. See ``app/core.py`` for why.

The live session implements the windowed streaming contract in
``docs/rules/engine.md``: each step re-decodes the last ``left + 2`` chunks
(the new chunk, its left context, and one chunk of reader conv halo), a chunk
freezes when it leaves the window and its audio moves to the session head, and
endpoint, hard-cut or flush re-decode the whole utterance with full context.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import numpy as np

from .accel import (
    CachedGemma4Encoder,
    HybridEncoderCache,
    PinnedStager,
    compile_model,
    hybrid_cache_enabled,
)
from .audio import (
    SAMPLE_RATE,
    Segment,
    Word,
    _noise_pad,
    build_segments,
    estimate_noise_sigma,
    leading_silence_samples,
    normalize_loudness,
    pad_for_decode,
    split_with_offsets,
)
from .config import Settings
from .core import BulkSubmission, EngineBusyError, EngineCore, _Deferred, _LiveStep
from .decoder import FastKenLMDecoder, extract_bias_words
from .diarize import Diarizer, OnnxDiarizer, SessionDiarizer, from_settings
from .vad import VAD, StreamVAD, VadConfig

__all__ = [
    "EngineBusyError",
    "EngineNotReady",
    "LiveSession",
    "LiveStream",
    "StreamEvent",
    "TranscriptionEngine",
]

logger = logging.getLogger(__name__)

#: One encoder frame is 40 ms at the model's 25 Hz frame rate.
FRAME_SAMPLES = 640
#: CTC blank id: unit 0 is blank, unit 1 is unk, 2.. are Gemma tokens.
BLANK_ID = 0

#: Vietnamese / code-switch opening and continuation words that rarely end a
#: complete thought. When the utterance's last word is one of these, the
#: endpointer adds extra patience so a mid-thought hesitation after "ok",
#: "cho" or "nhưng" does not prematurely split the utterance. Pure timing
#: control: it never edits transcript text.
_CONTINUATION_WORDS = frozenset(
    {
        "ok",
        "okay",
        "alo",
        "a",
        "dạ",
        "vâng",
        "ừ",
        "ờ",
        "à",
        "cho",
        "của",
        "và",
        "nhưng",
        "mà",
        "thì",
        "là",
        "với",
        "từ",
        "đến",
        "ở",
        "trong",
        "về",
        "nếu",
        "khi",
        "vì",
        "nên",
    }
)
#: The SentencePiece word-boundary marker that prefixes a word's first unit.
WORD_BOUNDARY = "\u2581"
#: One encoder frame is 40 ms; word timestamps land on this floor.
FRAME_SECONDS = 0.04
#: Absolute CTC-confidence floor for rescuing an opening word the beam dropped.
#: The old gate compared it against ``non_blank_mean``, which a loud main voice
#: inflates, so a quiet but real "alo" never cleared it. A fixed low floor keeps
#: real quiet onsets while still rejecting a near-silence hallucination.
LEAD_RESUME_FLOOR = 0.30


def _unit_runs(ids: np.ndarray) -> list[tuple[int, int, int]]:
    """``(unit_id, start_frame, end_frame_exclusive)`` per collapsed CTC run.

    Consecutive equal ids form one run; the run's frames are the ``[start, end)``
    span the unit was the argmax over. This is the frame-span record the word
    mapper needs on top of the plain collapse in :func:`_greedy_ids`.
    """
    runs: list[tuple[int, int, int]] = []
    n = len(ids)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ids[j + 1] == ids[i]:
            j += 1
        runs.append((int(ids[i]), i, j + 1))
        i = j + 1
    return runs


def word_timestamps(ids: np.ndarray, decode_units: Any) -> list[Word]:
    """Map a piece's per-frame argmax to word spans at the ``▁`` boundary.

    ``ids`` is the per-frame argmax over one piece. Each collapsed run is one
    unit; blank runs are dropped. A unit whose text opens with a sentencepiece
    boundary (``▁`` raw, a leading space after the tokenizer) opens a new word,
    so the word's start is its first unit's frame and its end is its last
    unit's frame, at the 40 ms frame floor. Times are relative to the piece; the
    caller adds the piece's offset in the source file.
    """
    words: list[Word] = []
    text = ""
    start = end = 0.0
    for unit_id, first, last in _unit_runs(ids):
        if unit_id == BLANK_ID:
            continue
        piece = decode_units([unit_id])
        if not piece:
            continue
        # A word opens at a sentencepiece boundary. The raw tokenizer keeps
        # it as "▁"; the checkpoint tokenizer renders it as a leading space.
        if piece[0] in (WORD_BOUNDARY, " "):
            if text:
                words.append(Word(text=text, start=start, end=end))
            text = piece[1:]
            start = first * FRAME_SECONDS
            end = last * FRAME_SECONDS
        else:
            text += piece
            end = last * FRAME_SECONDS
    if text:
        words.append(Word(text=text, start=start, end=end))
    return words


def _greedy_ids(ids: np.ndarray) -> list[int]:
    """Best-path CTC ids for one frame range: collapse repeats, drop blanks.

    ``ids`` is already the per-frame argmax (a 1D int array). This is the numpy
    mirror of the tail of ``quan_transcribe.model.greedy_decode`` so the live
    path never needs torch on the caller side and the test doubles stay
    torch-free.
    """
    keep = np.ones_like(ids, dtype=bool)
    keep[1:] = ids[1:] != ids[:-1]
    ids = ids[keep]
    return [int(i) for i in ids if i != BLANK_ID]


def _frame_confidences(log_probs: np.ndarray) -> np.ndarray:
    """Per-frame confidence of the greedy argmax, from log-softmax.

    ``log_probs`` is ``(T, V)``; the argmax's probability is ``exp(max log-prob)``
    per frame. This is the acoustic confidence the confidence-gated LM decode
    reads to decide whether the greedy opening word is trustworthy.
    """
    return np.exp(log_probs.max(axis=-1))


def _piece_stats(log_probs: np.ndarray) -> tuple[float, float]:
    """``(avg_logprob, no_speech_prob)`` of one piece's frame logits.

    ``avg_logprob`` is the mean log-prob of the greedy argmax over the
    non-blank frames; ``no_speech_prob`` is the fraction of blank argmax
    frames. Both are metadata computed from logits the decode already has, so
    they cost no extra forward pass. Returns ``(0.0, 0.0)`` for an empty piece.
    """
    if log_probs.ndim != 2 or log_probs.shape[0] == 0:
        return (0.0, 0.0)
    argmax = log_probs.argmax(-1)
    conf = np.exp(log_probs.max(axis=-1))
    nonblank = argmax != BLANK_ID
    avg = float(np.log(conf[nonblank]).mean()) if nonblank.any() else 0.0
    no_speech = float((~nonblank).mean())
    return (avg, no_speech)


def _is_phantom(log_probs: np.ndarray, peak_rms: float) -> bool:
    """True when a piece is near-silent noise that must not emit a word.

    A phantom is a piece whose peak RMS is below digital-speech level, whose
    blank-frame fraction is above 0.95, and whose mean non-blank log-prob is
    very negative: the model hallucinating a single word ("nhân", "máu") out of
    pure background noise. Real quiet speech (peak RMS ~0.09) never matches.
    """
    if peak_rms >= 2e-3:
        return False
    _avg, no_speech = _piece_stats(log_probs)
    if no_speech <= 0.95:
        return False
    avg, _ = _piece_stats(log_probs)
    return avg < -1.5


def _leading_word_confidence(argmax: np.ndarray, log_probs: np.ndarray) -> float:
    """Mean confidence of the first non-blank CTC run, the utterance's opening.

    Returns 0.0 when the piece has no speech. The confidence-gated LM decode
    compares this against the piece's mean confidence: an opening word that is
    acoustically stronger than average is kept even when beam search drops it.
    """
    conf = _frame_confidences(log_probs)
    for unit_id, first, last in _unit_runs(argmax):
        if unit_id != BLANK_ID:
            return float(conf[first:last].mean())
    return 0.0


def _agreed_word_prefix(prev: str, cur: str) -> str:
    """Longest word-prefix of ``cur`` that ``prev`` also has, word for word.

    This is the LocalAgreement rule: a word is stable only when two successive
    decodes agree on it. Returns the shared leading words of ``prev`` and
    ``cur``, or "" when they diverge on the first word.
    """
    if not prev or not cur:
        return ""
    prev_words = prev.split()
    cur_words = cur.split()
    shared = 0
    while (
        shared < len(prev_words)
        and shared < len(cur_words)
        and prev_words[shared] == cur_words[shared]
    ):
        shared += 1
    return " ".join(cur_words[:shared])


def _window_texts(
    logits: Any,
    lens: Any,
    index: int,
    chunk_frames: int,
    decode_units: Any,
) -> list[str]:
    """Per-chunk text of one window's logits, from a batched forward result.

    The argmax runs once over the whole window before any slicing, so a CUDA
    tensor is moved to CPU exactly once instead of per chunk. ``logits`` is a
    ``torch.Tensor`` on GPU or a numpy array; ``lens[index]`` is the real frame
    count for this piece. Each 12-frame block is greedy-decoded independently,
    exactly like the reference ``StreamChunks``.
    """
    n_frames = int(lens[index])
    if isinstance(logits, np.ndarray):
        ids = logits[index, :n_frames].argmax(-1)
    else:
        ids = logits[index, :n_frames].argmax(-1).detach().cpu().numpy()
    return [
        decode_units(_greedy_ids(ids[start : start + chunk_frames]))
        for start in range(0, n_frames, chunk_frames)
    ]


def split_window_batch(
    logits: Any,
    lens: Any,
    chunk_frames: int,
    decode_units: Any,
) -> list[list[str]]:
    """Per-chunk text for a whole batch of live windows, in one device sync.

    The batched counterpart of :func:`_window_texts`: instead of one argmax and
    one device-to-host copy per piece, it runs a single ``argmax`` over the whole
    ``(N, T, V)`` logits, moves the ``(N, T)`` id matrix to the host once, and
    then slices and greedy-decodes each piece on the CPU. A batch of N live steps
    therefore costs one D2H sync instead of N, which returns N-1 stream
    synchronizations to the scheduler per live batch.

    ``logits`` is a ``torch.Tensor`` on GPU or a numpy array; ``lens[i]`` is the
    real frame count for piece ``i`` (the rest is padding). Every piece shares
    ``chunk_frames`` and ``decode_units`` because a live batch groups steps of
    one decode signature over one model.
    """
    if isinstance(logits, np.ndarray):
        ids = logits.argmax(-1)
    else:
        ids = logits.argmax(-1).detach().cpu().numpy()
    out: list[list[str]] = []
    for index in range(ids.shape[0]):
        n_frames = int(lens[index])
        row = ids[index, :n_frames]
        out.append(
            [
                decode_units(_greedy_ids(row[start : start + chunk_frames]))
                for start in range(0, n_frames, chunk_frames)
            ]
        )
    return out


def _log_probs(logits: Any) -> np.ndarray:
    """log-softmax and device-to-host, tolerating a missing torch.

    On a real device this is ``torch.log_softmax(logits.float()).cpu().numpy()``.
    The test doubles hand back numpy log-probs directly and there is no torch to
    import, so the fallback passes them through unchanged.
    """
    try:
        import torch
    except ImportError:
        return np.asarray(logits, dtype=np.float32)
    if not isinstance(logits, torch.Tensor):
        # The test doubles hand back numpy log-probs even when torch is
        # installed; pass them through instead of calling tensor methods.
        return np.asarray(logits, dtype=np.float32)
    return torch.log_softmax(logits.float(), dim=-1).cpu().numpy()


class EngineNotReady(RuntimeError):
    """Raised when the model cannot be loaded."""


@dataclass
class StreamEvent:
    """One incremental update from a streaming decode.

    ``kind`` is ``"partial"`` (the newest chunk's words, a delta), ``"final"``
    (a finished utterance, re-decoded with full context) or ``"done"``.
    ``speaker`` is diarization metadata and stays empty when diarization is off.
    """

    kind: str
    text: str
    start: float
    end: float
    speaker: str | None = None

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": self.kind,
            "text": self.text,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
        }
        if self.speaker:
            payload["speaker"] = self.speaker
        return payload


class _AudioBuffer:
    """An append-only float32 audio buffer.

    Appending to one ndarray copies the whole buffer on every step, which is
    O(N^2) over a long utterance. This keeps the audio as a list of chunks and
    materialises the full waveform only when a decode needs it, so a 30 s
    utterance decoded in 0.48 s steps stays linear in the number of steps.
    """

    __slots__ = ("_chunks", "_len")

    def __init__(self) -> None:
        self._chunks: list[np.ndarray] = []
        self._len = 0

    def append(self, samples: np.ndarray) -> None:
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if samples.size:
            self._chunks.append(samples)
            self._len += samples.size

    def __len__(self) -> int:
        return self._len

    def full(self) -> np.ndarray:
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)
        if len(self._chunks) == 1:
            return self._chunks[0]
        return np.concatenate(self._chunks)

    def tail(self, n: int) -> np.ndarray:
        """The last ``n`` samples, without materialising the whole buffer."""
        if n <= 0 or self._len == 0:
            return np.zeros(0, dtype=np.float32)
        if n >= self._len:
            return self.full()
        out: list[np.ndarray] = []
        remaining = n
        for chunk in reversed(self._chunks):
            if chunk.size <= remaining:
                out.append(chunk)
                remaining -= chunk.size
            else:
                out.append(chunk[chunk.size - remaining :])
                remaining = 0
                break
        out.reverse()
        return out[0] if len(out) == 1 else np.concatenate(out)

    def slice(self, start: int, end: int) -> np.ndarray:
        return self.full()[start:end]

    def drop_front(self, n: int) -> None:
        if n <= 0:
            return
        if n >= self._len:
            self.clear()
            return
        self._chunks = [self.full()[n:]]
        self._len -= n

    def keep_tail(self, n: int) -> None:
        if n >= self._len:
            return
        self._chunks = [self.tail(n)]
        self._len = n

    def clear(self) -> None:
        self._chunks = []
        self._len = 0


class LiveSession:
    """Windowed streaming decode of one live utterance.

    The utterance buffer is decoded in causal windows of ``left + 2`` chunks:
    the new chunk, its left context, and one chunk of halo for the reader's
    causal conv. The encoder is causal (``attention_context_right = 0``), so a
    window never looks ahead. Each step decodes the window and keeps the newest
    chunk's text as the partial; when the window slides past a chunk, that
    chunk's audio moves to the session head and its text can no longer change.

    On endpoint (a pause with no new tokens), hard cut (``max_utterance_s``) or
    flush, the whole utterance is re-decoded with full context and emitted as
    the final text, replacing every partial. The buffer trims only while the
    streaming VAD has not latched speech, so in-flight words are never dropped;
    a trim clears the head and window state with it.

    The step is split into :meth:`prepare` (buffer + hard cut, no model call)
    and :meth:`commit` (freeze + endpoint), so the scheduler can batch the
    window forward passes of several concurrent sessions into one launch.
    :meth:`accept` runs both in one call for the single-session path.
    """

    def __init__(
        self,
        engine: TranscriptionEngine,
        *,
        left_chunks: int | None,
        endpoint_s: float,
        max_utterance_s: float,
        beam_width: int,
        decoder: Any,
        stream_vad: StreamVAD | None = None,
        manual_commit: bool = False,
    ) -> None:
        self._engine = engine
        self.left_chunks = left_chunks
        self.endpoint_s = endpoint_s
        self.max_utterance_s = max_utterance_s
        self.beam_width = beam_width
        self.decoder = decoder
        #: When True the endpoint rule never fires: only an explicit
        #: ``input_audio_buffer.commit`` (or the ``max_utterance_s`` hard cut)
        #: ends the utterance. Set by the realtime ``turn_detection: null``.
        self.manual_commit = manual_commit
        self.chunk = max(1, round(engine.settings.stream_step_seconds * SAMPLE_RATE))
        self.chunk_frames = self._chunk_frames()
        self._buf = _AudioBuffer()
        #: Frozen audio: the chunks that already left the decode window, kept as
        #: a list so freezing a chunk never copies the whole head.
        self._head: list[np.ndarray] = []
        #: Frozen text: the transcripts of the chunks that left the window. The
        #: partial is the head text plus the live window's text, so the whole
        #: utterance so far is emitted, never just the newest chunk.
        self._head_text = ""
        #: Per-chunk texts of the previous window, so a chunk that departs the
        #: window can have its text frozen alongside its audio.
        self._prev_texts: list[str] = []
        self.prev_first = 0
        self.prev_window = np.zeros(0, dtype=np.float32)
        self.have_window = False
        self.partial = ""
        self.last_partial = ""
        #: LocalAgreement state. ``_stable`` is the committed word prefix that
        #: two successive decodes agreed on; ``_prev_raw`` is the last raw
        #: partial. The emitted partial only ever extends ``_stable``, so a
        #: committed word never disappears across chunk boundaries.
        self._stable = ""
        self._prev_raw = ""
        #: Set by the commit that first emits a non-empty partial of an
        #: utterance, so the scheduler can time time-to-first-partial.
        self._onset = False
        #: How many leading chunks of the current forward input are synthetic
        #: lead-in (chunk-0 left context), sliced off before commit.
        self._lead_chunks = 0
        #: Latched for the whole utterance: once any speech is seen the buffer
        #: is never trimmed mid-sentence, and it resets only at an utterance
        #: boundary (endpoint, hard cut, flush).
        self._utterance_has_speech = False
        #: How many consecutive steps the hypothesis has not changed, in steps.
        #: The endpointer reads this as the CTC blank tail.
        self._blank_steps = 0
        #: The previous step's accumulated text, for the stability signal.
        self._last_accumulated = ""
        #: One streaming step in seconds, derived from the chunk size.
        self._step_s = self.chunk / SAMPLE_RATE
        self.svad = stream_vad
        self.has_speech = False
        self.svad_silence = 0.0
        #: Waveform of the most recent final utterance, for per-utterance
        #: speaker identification when diarization is on.
        self.last_final_audio = np.zeros(0, dtype=np.float32)
        #: Per-session encoder cache for the hybrid streaming path. Created only
        #: when STREAM_CACHE=hybrid|full. The cache-aware forward is parity-gated,
        #: so until it lands the session still decodes the windowed path and this
        #: object only tracks the per-session cache lifecycle.
        self._cache: HybridEncoderCache | None = (
            HybridEncoderCache()
            if hybrid_cache_enabled(engine.settings.stream_cache)
            else None
        )

    def _chunk_frames(self) -> int:
        asr = self._engine._asr
        frames = getattr(getattr(asr, "model", None), "cfg", None)
        return int(getattr(frames, "chunk_frames", 12) or 12)

    @property
    def head(self) -> np.ndarray:
        """The frozen audio that has left the decode window."""
        return self._head_audio()

    # -- decoding ------------------------------------------------------------

    def _window(self) -> np.ndarray:
        """The last ``left + 2`` chunks of the buffer: the decode window."""
        if self.left_chunks is None or self.chunk <= 0:
            return self._buf.full()
        limit = (self.left_chunks + 2) * self.chunk
        return self._buf.tail(limit)

    def _head_audio(self) -> np.ndarray:
        if not self._head:
            return np.zeros(0, dtype=np.float32)
        if len(self._head) == 1:
            return self._head[0]
        return np.concatenate(self._head)

    def _freeze(self, audio: np.ndarray) -> None:
        if audio.size:
            self._head.append(audio)

    def forward_window(self, window: np.ndarray | None) -> np.ndarray | None:
        """The window to forward, with a synthetic lead-in for a fresh utterance.

        When speech starts right at ``t = 0`` the first chunk has no left
        context, so the model hears a hard cut. If the utterance is newly
        started and the window opens with less than half a chunk of silence,
        prepend one chunk of noise-matched lead-in to the forward input only.
        ``commit`` slices the extra chunk's text off, so ``self._buf`` and the
        frozen head stay clean. Returns the window unchanged otherwise.
        """
        self._lead_chunks = 0
        if window is None or self.chunk <= 0:
            return window
        fresh = (
            self.prev_first == 0
            and not self.have_window
            and len(self._buf) <= self.chunk
        )
        if fresh and leading_silence_samples(window) < self.chunk // 2:
            sigma = min(estimate_noise_sigma(window), 1e-3)
            seed = (len(self._buf) * 1000003) & 0xFFFFFFFF
            self._lead_chunks = 1
            return np.concatenate([_noise_pad(self.chunk, sigma, seed), window])
        return window

    def _decode_window(self, window: np.ndarray) -> list[str]:
        """Per-chunk text of one streaming window decode.

        One forward pass over the window, then the frame logits are sliced at
        chunk boundaries and greedy-decoded per chunk, exactly like the
        reference ``StreamChunks``: the last entry is the only mutable one.
        """
        asr = self._engine._asr
        if asr is None:
            raise EngineNotReady("the model is not loaded")
        if self._cache is not None:
            self._cache.note_step()
        # Opt-in cache-aware forward: when STREAM_CACHE=hybrid and the loaded
        # model supports it, run only the new chunk against the session cache.
        # Any structural mismatch falls back to the windowed forward below.
        encoder = self._engine._hybrid_encoder
        if encoder is not None and encoder.supported and self._cache is not None:
            try:
                logits, lens = encoder.forward_step(
                    window, self._cache, self.left_chunks
                )
                return _window_texts(
                    logits, lens, 0, self.chunk_frames, asr.decode_units
                )
            except Exception:  # pragma: no cover - parity gate decides
                logger.debug("hybrid step fell back to windowed", exc_info=True)
        logits, lens = asr._forward([window], True, self.left_chunks)
        return _window_texts(logits, lens, 0, self.chunk_frames, asr.decode_units)

    def decode_texts(self, logits: Any, lens: Any, index: int) -> list[str]:
        """Per-chunk text for one piece of a batched window forward result."""
        asr = self._engine._asr
        return _window_texts(logits, lens, index, self.chunk_frames, asr.decode_units)

    def final_text(self, wav: np.ndarray) -> str:
        """Full-context decode of the frozen head plus the unfrozen tail.

        Public: the single-session path (:meth:`accept`, :meth:`flush`) decodes a
        final with this directly. The batched live path uses :meth:`prepare_final`
        to assemble the audio and lets ``EngineCore`` run many finals through one
        forward pass instead.
        """
        asr = self._engine._asr
        if asr is None:
            raise EngineNotReady("the model is not loaded")
        padded = self.prepare_final(wav)
        if padded.size == 0:
            return ""
        return asr._run([padded], False, None, self.decoder, self.beam_width)[0]

    def prepare_final(self, wav: np.ndarray) -> np.ndarray:
        """Assemble the padded full-context audio for one final, without decoding.

        Same head-concat and padding as :meth:`final_text`, but it stops at the
        padded waveform so the scheduler can batch many finals into a single
        forward pass. Returns an empty array when there is nothing to decode.
        """
        head = self._head_audio()
        rest = wav
        if len(head) > 0 and len(head) <= len(wav):
            rest = wav[len(head) :]
        full = np.concatenate([head, rest]) if len(head) > 0 else rest
        if full.size == 0:
            return np.zeros(0, dtype=np.float32)
        lead = self._engine._lead_in_samples()
        padded, _lead = pad_for_decode(full, 0, len(full), lead_samples=lead)
        return padded

    # -- the step ------------------------------------------------------------

    def prepare(
        self, samples: np.ndarray, vad_state: tuple[bool, float] | None = None
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Append audio, track speech, run the hard cut. No model call.

        Returns ``(window, hard)``: ``window`` is the decode window (or ``None``
        when there is nothing to decode), ``hard`` is the audio a hard cut
        removed and that the caller re-decodes with full context. ``vad_state``
        is ``(has_speech, silence_s)`` computed on the caller thread; when it is
        ``None`` the session feeds its own streaming VAD here.
        """
        self._buf.append(samples)
        if vad_state is not None:
            self.has_speech, self.svad_silence = vad_state
        else:
            self._track_speech(samples)

        # A long stretch without a pause: hard cut at the quietest point.
        hard: np.ndarray | None = None
        if (
            self.max_utterance_s > 0
            and len(self._buf) > self.max_utterance_s * SAMPLE_RATE
        ):
            pieces = split_with_offsets(self._buf.full(), self.max_utterance_s)
            if pieces:
                _, cut_start, cut_end = pieces[0]
                hard = self._buf.slice(cut_start, cut_end)
                self._buf.drop_front(cut_end)
                self._reset_window_state()

        window = self._window()
        if len(window) == 0:
            return None, hard
        return window, hard

    def commit(
        self,
        window: np.ndarray | None,
        texts: list[str],
        hard_cut: np.ndarray | None = None,
    ) -> tuple[list[tuple[np.ndarray, str]], str]:
        """Freeze departed chunks, update the partial, run the endpoint rule.

        Returns ``(finals_pending, partial)``. ``finals_pending`` is a list of
        ``(wav, kind)`` pairs: the audio of each finished utterance and whether
        it came from a hard cut (``"hard"``) or the endpoint rule (``"endpoint"``).
        Nothing is decoded here — the caller decodes the finals, either one at a
        time (:meth:`accept`) or batched across sessions (``EngineCore``), so a
        30 s hard cut never blocks the rest of the live batch.

        The partial is the whole utterance so far: the frozen head text plus the
        live window's per-chunk texts. Freezing a chunk moves both its audio and
        its text to the head, so no chunk's words are ever lost when the window
        slides past it. The endpoint is a multi-signal rule: trailing silence
        (from the streaming VAD, monotonic) against an adaptive patience that is
        longest for the first one or two words, gated on the hypothesis being
        stable and the CTC blank tail persisting.
        """
        finals_pending: list[tuple[np.ndarray, str]] = []
        if hard_cut is not None:
            finals_pending.append((hard_cut, "hard"))
            self.last_final_audio = hard_cut

        if texts and window is not None:
            if self._lead_chunks:
                # Drop the synthetic lead-in chunk's text before freezing.
                texts = texts[self._lead_chunks :]
                self._lead_chunks = 0
            # Freeze every chunk that left the window since the last step: its
            # text can no longer change, only its audio moves to the head. Its
            # text freezes too, so the accumulated partial keeps it.
            total = (len(self._buf) + self.chunk - 1) // self.chunk
            win_chunks = (len(window) + self.chunk - 1) // self.chunk
            first = max(0, total - win_chunks)
            if self.have_window:
                for i in range(self.prev_first, first):
                    off = (i - self.prev_first) * self.chunk
                    end = min(off + self.chunk, len(self.prev_window))
                    if off < end:
                        self._freeze(self.prev_window[off:end])
                    t_idx = i - self.prev_first
                    if t_idx < len(self._prev_texts) and self._prev_texts[t_idx]:
                        self._head_text = (
                            f"{self._head_text} {self._prev_texts[t_idx]}".strip()
                        )
            self.prev_first = first
            self.prev_window = window
            self._prev_texts = list(texts)
            self.have_window = True
            window_text = " ".join(t for t in texts if t)
            self.partial = (
                f"{self._head_text} {window_text}".strip()
                if self._head_text
                else window_text
            )
        else:
            self.partial = ""

        quiet = self.svad_silence
        has_speech = self.has_speech
        if self.svad is None:
            quiet = self._quiet_tail_seconds()
            has_speech = self.partial != ""
        if has_speech:
            self._utterance_has_speech = True

        if not self._utterance_has_speech:
            # Nothing said yet: drop old silence, keeping a chunk-aligned tail so
            # the window geometry never shifts. The trim never runs once speech
            # has latched, so in-flight words are never dropped. A trim clears
            # the head and window state with it.
            if len(self._buf) > 3 * SAMPLE_RATE:
                self._buf.keep_tail(2 * self.chunk)
                self._reset_window_state()
        else:
            accumulated = self.partial
            words = len(accumulated.split())
            # Adaptive patience: the first one or two words of an utterance are
            # the most likely to be cut by a short pause ("ok", "alo"), so they
            # get up to one extra endpoint window; the bonus fades as the
            # sentence grows and the speaker's rate carries them forward.
            bonus = 1.0 if words <= 1 else max(0.0, 1.0 - (words - 1) / 2.0)
            # A trailing continuation word ("ok", "cho", "nhưng") means the
            # thought is not finished: hold the endpoint a little longer.
            if words and accumulated.split()[-1] in _CONTINUATION_WORDS:
                bonus += 0.4
            patience = self.endpoint_s * min(2.0, 1.0 + bonus)
            stable = accumulated == self._last_accumulated
            # The blank tail counts the current step too: a hypothesis that is
            # stable right now has already held for one step, which is the CTC
            # blank tail the endpoint needs. Combining it with the trailing
            # silence and the adaptive patience ends the utterance only on a
            # real pause, never mid-word.
            ctc_blank_s = (self._blank_steps + 1 if stable else 0) * self._step_s
            if (
                not self.manual_commit
                and stable
                and quiet >= patience
                and ctc_blank_s >= self._step_s
            ):
                # A pause with a stable hypothesis ends the utterance: capture
                # its audio and start over. The caller decodes it fully.
                audio = self._buf.full()
                finals_pending.append((audio, "endpoint"))
                self.last_final_audio = audio
                self._reset_window()

        # Track the hypothesis stability and the CTC blank tail for the next
        # step's endpoint rule.
        if self.partial != self._last_accumulated:
            self._blank_steps = 0
            self._last_accumulated = self.partial
        else:
            self._blank_steps += 1
        self.last_partial = self.partial

        # LocalAgreement-2 on the accumulated whole-utterance string: the
        # emitted partial only ever extends the committed stable prefix, so a
        # word agreed across two successive decodes never disappears when the
        # newest chunk's text flickers. The final is always the full-context
        # decode, so the native-output contract's exactness is untouched.
        raw = self.partial
        self._onset = bool(raw) and not self._prev_raw
        if raw:
            agreed = _agreed_word_prefix(self._prev_raw, raw)
            if agreed.startswith(self._stable) and raw.startswith(self._stable):
                self._stable = agreed
            emitted = raw if raw.startswith(self._stable) else self._stable
            self._prev_raw = raw
        else:
            emitted = ""
            self._stable = ""
            self._prev_raw = ""
        return finals_pending, emitted

    def accept(
        self, samples: np.ndarray, vad_state: tuple[bool, float] | None = None
    ) -> tuple[list[str], str]:
        """Add audio and decode in one call. Returns (finals, partial)."""
        window, hard = self.prepare(samples, vad_state)
        texts = (
            self._decode_window(self.forward_window(window))
            if window is not None
            else []
        )
        pending, partial = self.commit(window, texts, hard)
        finals: list[str] = []
        for wav, _kind in pending:
            text = self.final_text(wav)
            if text:
                finals.append(text)
        return finals, partial

    def flush(self) -> str:
        """Finish the utterance in progress and return it (may be empty)."""
        text = ""
        if len(self._buf) > SAMPLE_RATE // 10:
            text = self.final_text(self._buf.full())
            self.last_final_audio = self._buf.full()
        self._reset_window()
        return text

    # -- speech tracking and resets ------------------------------------------

    def _track_speech(self, samples: np.ndarray) -> None:
        """Feed the streaming VAD and mirror its latched state here."""
        if self.svad is None:
            return
        self.svad.process_frame(samples)
        self.has_speech = self.svad.has_speech
        self.svad_silence = self.svad.silence_s

    def _quiet_tail_seconds(self) -> float:
        """Energy quiet-tail fallback when no streaming VAD is attached."""
        buf = self._buf
        win = 800  # 50 ms
        total = len(buf)
        # Dynamic floor: the buffer's own quiet energy (median of the quietest
        # half of its 50 ms frames, times 4), bounded to [1e-6, 1e-4] so a quiet
        # mic is not read as permanent silence and a noisy line does not block
        # endpointing forever.
        n_frames = total // win
        if n_frames < 2:
            threshold = 1e-4
        else:
            energies = np.array(
                [
                    float(
                        np.mean(
                            buf.slice(i * win, (i + 1) * win).astype(np.float64) ** 2
                        )
                    )
                    for i in range(n_frames)
                ]
            )
            quiet = np.sort(energies)[: max(1, n_frames // 2)]
            threshold = min(max(float(np.median(quiet)) * 4.0, 1e-6), 1e-4)
        tail = 0.0
        pos = total
        while pos - win >= 0:
            frame = buf.slice(pos - win, pos)
            if float(np.mean(frame.astype(np.float64) ** 2)) < threshold:
                tail += win / SAMPLE_RATE
                pos -= win
            else:
                break
        return tail

    def _reset_window_state(self) -> None:
        """Clear window bookkeeping and the speech latch, keep the buffer."""
        self._head = []
        self._head_text = ""
        self._prev_texts = []
        self.prev_first = 0
        self.prev_window = np.zeros(0, dtype=np.float32)
        self.have_window = False
        self.partial = ""
        self.last_partial = ""
        self._stable = ""
        self._prev_raw = ""
        self._onset = False
        self._utterance_has_speech = False
        self._blank_steps = 0
        self._last_accumulated = ""
        self.has_speech = False
        self.svad_silence = 0.0
        if self._cache is not None:
            self._cache.reset()
        if self.svad is not None:
            self.svad.reset()

    def _reset_window(self) -> None:
        """Clear the utterance buffer and the window bookkeeping together."""
        self._buf.clear()
        self._reset_window_state()


class TranscriptionEngine:
    """Loads QUAN-Transcribe once and serves transcription calls."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._asr: Any | None = None
        self._load_lock = threading.Lock()
        self._core_lock = threading.Lock()
        self._load_error: str | None = None
        self._load_seconds: float | None = None
        self._loaded_at: float | None = None
        self.requests = 0
        self.requests_success = 0
        self.requests_failed = 0
        self.audio_seconds = 0.0
        self.decode_seconds = 0.0
        self._is_loading: bool = False
        # The one thread that touches the model. Created on load, once the
        # sample-rate-derived budget can be trusted, and always present: even a
        # single request runs through it, so there is exactly one code path.
        self._core: EngineCore | None = None
        # Voice activity detection runs on request threads, never the model
        # thread, so it never blocks a decode. Created on first use.
        self._vad: VAD | None = None
        # Diarization is metadata only; the Noop pays nothing when disabled.
        self._diarizer: Diarizer | None = None
        # Pinned staging buffer for the live path's small H2D copies. Created on
        # first live forward once the device is known; None when pinning is off.
        self._stager: PinnedStager | None = None
        #: True when TORCH_COMPILE was asked for but torch.compile fell back to
        #: the eager model, counted in /metrics.
        self._compile_fallback = False
        #: Lead-in samples for the adaptive encoder lead-in, derived once from
        #: the checkpoint's own config.json (chunk_frames / frame_rate).
        self._lead_in: int | None = None
        #: App-owned fast KenLM decoders, one per shared base decoder instance.
        self._fast_decoders: dict[int, FastKenLMDecoder] = {}
        #: Cache-aware gemma4 encoder, built once when STREAM_CACHE=hybrid and
        #: the loaded model supports it; None keeps the windowed forward.
        self._hybrid_encoder: CachedGemma4Encoder | None = None
        #: Per-live-session hybrid cache state, keyed by session id.
        self._hybrid_caches: dict[int, HybridEncoderCache] = {}

    # -- lifecycle -----------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._asr is not None

    @property
    def is_loading(self) -> bool:
        return self._is_loading

    @property
    def is_ready(self) -> bool:
        return self._asr is not None and self._load_error is None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def loaded_at(self) -> float | None:
        """Unix timestamp of the successful load, or ``None``."""
        return self._loaded_at

    def load(self) -> Any:
        """Load the model if needed and return the ``QuanTranscribe`` instance."""
        if self._asr is not None:
            self._ensure_core()
            return self._asr
        with self._load_lock:
            if self._asr is not None:
                self._ensure_core()
                return self._asr
            if self._load_error is not None:
                raise EngineNotReady(self._load_error)
            self._is_loading = True
            try:
                self._asr = self._load()
                return self._asr
            finally:
                self._is_loading = False

    def _ensure_core(self) -> EngineCore:
        """Return the model thread, starting it exactly once.

        Called whenever the model is known to be resident, so the invariant
        "loaded implies a core exists" holds no matter how ``_asr`` was set
        (a real load, or a test injecting a stub).
        """
        if self._core is not None:
            return self._core
        with self._core_lock:
            if self._core is None:
                self._start_core()
        return self._core

    def _load(self) -> Any:
        settings = self.settings
        import os

        if settings.hf_token:
            os.environ.setdefault("HF_TOKEN", settings.hf_token)
        if settings.hf_home:
            # Never write cache files inside the mounted model path.
            os.environ.setdefault("HF_HOME", settings.hf_home)

        try:
            from quan_transcribe import QuanTranscribe
        except ImportError as exc:  # pragma: no cover - image always has it
            raise EngineNotReady(
                "the 'quan-transcribe' package is not installed"
            ) from exc

        lm: bool | str = False
        if settings.lm_path:
            lm = settings.lm_path
        elif settings.use_lm:
            lm = True

        started = time.time()
        logger.info(
            "loading model %s (device=%s, lm=%s)",
            settings.model_path,
            settings.device or "auto",
            lm,
        )
        try:
            asr = QuanTranscribe.from_pretrained(
                settings.model_path, device=settings.device, lm=lm
            )
        except Exception as exc:
            self._load_error = f"failed to load {settings.model_path}: {exc}"
            logger.exception("model load failed")
            raise EngineNotReady(self._load_error) from exc

        # ``lm_config.json`` ships tuned values; an explicit setting wins.
        decoder = getattr(asr, "lm_decoder", None)
        if decoder is not None:
            if settings.lm_alpha is not None:
                decoder.alpha = settings.lm_alpha
            if settings.lm_beta is not None:
                decoder.beta = settings.lm_beta
            logger.info(
                "kenlm beam search ready (beam_width=%d, alpha=%s, beta=%s)",
                settings.beam_width,
                decoder.alpha,
                decoder.beta,
            )

        self._load_seconds = time.time() - started
        self._loaded_at = time.time()
        self._configure_torch(asr)
        # Compile the forward once, here, so every later launch reuses the graph.
        # A no-op unless TORCH_COMPILE=1 and the device is CUDA.
        model = getattr(asr, "model", None)
        if model is not None:
            asr.model, compiled = compile_model(model, self.settings.torch_compile)
            self._compile_fallback = self.settings.torch_compile and not compiled
            # Opt-in cache-aware live forward. Built once; unsupported models
            # (fakes, non-gemma4) keep supported=False and stay windowed.
            if hybrid_cache_enabled(self.settings.stream_cache):
                self._hybrid_encoder = CachedGemma4Encoder(model)
        self._ensure_core()
        logger.info(
            "model ready in %.1fs on %s (profile=%s)",
            self._load_seconds,
            asr.device,
            self.settings.profile,
        )
        return asr

    def _configure_torch(self, asr: Any) -> None:
        """Apply the throughput knobs that only take effect before the first pass.

        TF32 lets Ampere and later run FP32 matmuls on the tensor cores. For a
        CTC model the precision loss is irrelevant next to the speedup, so it is
        on by default; ``TF32=false`` restores exact FP32.
        """
        try:
            import torch
        except ImportError:  # pragma: no cover - torch is in the image
            return

        if self.settings.tf32 and asr.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            logger.info("TF32 matmuls enabled")

        # On CPU the model is a plain FP32 GEMM pipeline and scales with cores,
        # so an explicit thread count is the main lever there. Leaving it unset
        # keeps torch's own heuristic.
        threads = self.settings.cpu_threads
        if threads is not None and threads > 0:
            torch.set_num_threads(threads)
            logger.info("torch limited to %d CPU thread(s)", threads)

    def _start_core(self) -> None:
        """Bring up the model thread with the configured scheduling knobs."""
        from .adaptive import AdaptiveBatchController

        adaptive = AdaptiveBatchController(
            window_ms=self.settings.microbatch_max_wait_ms,
            microbatch_max_wait_ms=self.settings.microbatch_max_wait_ms,
            subbatch_seconds=self.settings.subbatch_seconds,
            sample_rate=SAMPLE_RATE,
            window_pinned=False,
            subbatch_pinned=self.settings.subbatch_seconds > 0.0,
        )
        self._core = EngineCore(
            self._run_batch,
            sample_rate=SAMPLE_RATE,
            window_ms=self.settings.microbatch_max_wait_ms,
            max_requests=self.settings.microbatch_max_requests,
            batch_seconds=self.settings.batch_seconds,
            subbatch_seconds=self.settings.subbatch_seconds,
            max_queued_pieces=self.settings.max_queue,
            max_queued_interactive=self.settings.max_interactive,
            interactive_window_ms=self.settings.interactive_window_ms,
            run_forward=self._run_forward,
            split_logits=_window_texts,
            split_logits_batch=split_window_batch,
            length_buckets=self.settings.length_buckets,
            deferred_pool_workers=self.settings.deferred_pool_workers,
            deferred_pool_max_inflight=self.settings.deferred_pool_max_inflight,
            adaptive=adaptive,
        )
        self._core.start()
        logger.info(
            "engine core on (%s)",
            self.settings.batching_summary,
        )

    def warmup(self) -> None:
        """Run silent forwards so the first real request is not slow.

        With ``torch.compile`` the graph is captured per shape, so warmup covers
        every length bucket the scheduler can produce plus the live-window shape
        the streaming path uses every step. Without compile one silent pass is
        enough to page in the weights. The count stays bounded so startup meets
        the warmup bar.
        """
        try:
            asr = self.load()
        except EngineNotReady:
            return
        try:
            # Always page in the weights with one short bulk pass.
            self._submit(
                lambda: asr._forward(
                    [np.zeros(int(0.5 * SAMPLE_RATE), np.float32)], False, None
                )
            )
            # With compile on, capture one graph per length bucket.
            if self.settings.torch_compile and self.settings.length_buckets:
                for bucket in self.settings.length_buckets:
                    wav = np.zeros(int(bucket * SAMPLE_RATE), np.float32)
                    self._submit(lambda w=wav: asr._forward([w], False, None))
            # And the live-window shape, in streaming mode.
            window_chunks = (self.settings.left_chunks or 8) + 2
            live = np.zeros(window_chunks * round(0.48 * SAMPLE_RATE), np.float32)
            self._submit(
                lambda w=live: asr._forward([w], True, self.settings.left_chunks)
            )
        except Exception:
            logger.debug("warmup failed", exc_info=True)

    # -- introspection -------------------------------------------------------

    def info(self) -> dict[str, Any]:
        asr = self._asr
        device = str(getattr(asr, "device", self.settings.device or "unknown"))
        cfg = getattr(getattr(asr, "model", None), "cfg", None)
        chunk_frames = int(getattr(cfg, "chunk_frames", 12) or 12)
        decoder = getattr(asr, "lm_decoder", None)
        return {
            "model": self.settings.served_model_name,
            "model_path": self.settings.model_path,
            "loaded": self.is_loaded,
            "loading": self._is_loading,
            "ready": self.is_ready,
            "device": device,
            "profile": self.settings.profile,
            "language": "vi",
            "model_type": getattr(cfg, "model_type", None),
            "encoder_id": getattr(cfg, "encoder_id", None),
            "frame_rate": getattr(cfg, "frame_rate", None) or 25,
            "lm": decoder is not None,
            "lm_path": self.settings.lm_path,
            "lm_alpha": getattr(decoder, "alpha", self.settings.lm_alpha),
            "lm_beta": getattr(decoder, "beta", self.settings.lm_beta),
            "beam_width": self.settings.beam_width,
            "chunk_seconds": chunk_frames * 0.04,
            "stream_step_seconds": self.settings.stream_step_seconds,
            "left_chunks": self.settings.left_chunks,
            "microbatch_seconds": self.settings.microbatch_seconds,
            "microbatch_max_requests": self.settings.microbatch_max_requests,
            "microbatch_max_wait_ms": self.settings.microbatch_max_wait_ms,
            "max_queue": self.settings.max_queue,
            "max_interactive": self.settings.max_interactive,
            "subbatch_seconds": self.settings.subbatch_seconds,
            "tf32": self.settings.tf32,
            "diarization": self.settings.diarization_enabled,
            "vad": self._vad.stats()
            if self._vad is not None
            else {"enabled": self.settings.use_vad},
            "load_error": self._load_error,
            "load_seconds": self._load_seconds,
            "loaded_at": self._loaded_at,
        }

    def metrics(self) -> dict[str, Any]:
        rtf = (self.decode_seconds / self.audio_seconds) if self.audio_seconds else None
        core = self._core.stats() if self._core is not None else None
        return {
            "requests_total": self.requests,
            "requests_success": self.requests_success,
            "requests_failed": self.requests_failed,
            "audio_seconds_total": round(self.audio_seconds, 3),
            "total_audio_seconds": round(self.audio_seconds, 3),
            "decode_seconds_total": round(self.decode_seconds, 3),
            "realtime_factor": round(rtf, 4) if rtf else None,
            "rtf": round(rtf, 4) if rtf else None,
            "loaded": self.is_loaded,
            "compile_fallbacks": int(self._compile_fallback),
            "core": core,
            "vad": self._vad.stats() if self._vad is not None else None,
        }

    def describe_device(self) -> str:
        try:
            import torch

            if torch.cuda.is_available():
                return f"cuda ({torch.cuda.get_device_name(0)})"
            if (
                getattr(torch.backends, "mps", None)
                and torch.backends.mps.is_available()
            ):
                return "mps"
        except ImportError:
            # torch is absent only in a stripped-down test environment.
            pass
        return self.settings.device or "cpu"

    # -- decoding ------------------------------------------------------------

    def _decoder(self, use_lm: bool | None = None):
        """The KenLM decoder, or ``None`` to force greedy decoding.

        ``use_lm=True`` on a deployment without a loaded LM is an error rather
        than a silent fall back to greedy decoding: the caller asked for the
        accuracy the LM provides, and silently returning worse output would hide
        a misconfigured deployment.
        """
        asr = self._asr
        if use_lm is False or not self.settings.supports_lm:
            if use_lm:
                raise EngineNotReady(
                    "no KenLM model is loaded; start the server with USE_LM=true "
                    "(the lm/ folder is fetched from the model repo) or set "
                    "LM_PATH to a local KenLM model"
                )
            return None
        decoder = getattr(asr, "lm_decoder", None) if asr is not None else None
        if decoder is None and use_lm:
            raise EngineNotReady("the model loaded without a KenLM decoder")
        if decoder is None:
            return None
        # Wrap the shared KenLM decoder in the app-owned fast decoder once per
        # base instance, so blank-skipping and per-call bias/alpha apply without
        # mutating quan_transcribe's decoder.
        cached = self._fast_decoders.get(id(decoder))
        if cached is None or cached.base is not decoder:
            cached = FastKenLMDecoder(decoder)
            self._fast_decoders[id(decoder)] = cached
        return cached

    def _submit(self, call):
        """Run ``call`` on the model thread, or inline if the core is absent.

        The core only exists once the model is loaded. A few callers (``flush``
        of a session that never decoded a block) can fire before that, and one
        test constructs an engine without ever calling :meth:`load`; both fall
        back to running directly, which is safe because in those cases nothing
        else can be touching the model yet.
        """
        core = self._core
        if core is None:
            return call()
        return core.submit(call)

    def _run_batch(self, wavs: list[np.ndarray], context: Any) -> list[str] | _Deferred:
        """Model work for one bulk sub-batch. Called on the model thread only.

        Greedy pieces decode entirely here. With a KenLM decoder the model
        thread runs the forward and the log-softmax, moves the log-probs to
        CPU, and returns a :class:`~app.core._Deferred` whose per-piece beam
        searches run on the worker pool, so the next forward starts now.

        When the context's fifth element is a sink list (word-level timestamps
        requested), the per-frame argmax of each piece is appended to it, so
        the caller can map units to word spans without a second forward.
        """
        asr = self._asr
        if asr is None:  # pragma: no cover - guarded by load() before enqueue
            raise EngineNotReady("the model is not loaded")
        streaming, left_chunks, decoder, beam_width = context[:4]
        sink = context[4] if len(context) > 4 else None
        # Per-piece bias words (from each piece's OpenAI ``prompt``), aligned
        # with ``wavs``. Pieces with different prompts still share one GPU
        # forward batch; only their CPU decode closure differs.
        bias_list = context[5] if len(context) > 5 else None
        # Per-piece confidence sink (avg_logprob, no_speech_prob), aligned with
        # ``wavs``. Filled by both decode branches so verbose_json reports real
        # confidence instead of the 0.0 fallback.
        stats_sink = context[6] if len(context) > 6 else None

        if decoder is None:
            if sink is None:
                texts = asr._run(wavs, streaming, left_chunks, None, beam_width)
                if stats_sink is not None:
                    # The greedy text came from asr._run, which hides its logits;
                    # one extra forward gives the frame logits the stats need.
                    # Doubles that only implement _run hand back None (or a
                    # single-row batch), so guard and leave those pieces' stats
                    # None rather than crashing the whole batch.
                    logits, lens = asr._forward(wavs, streaming, left_chunks)
                    if logits is not None and lens is not None:
                        lp_all = _log_probs(logits)
                        for index in range(len(wavs)):
                            if index < lp_all.shape[0]:
                                stats_sink.append(
                                    _piece_stats(lp_all[index, : int(lens[index])])
                                )
                            else:
                                stats_sink.append(None)
                    else:
                        stats_sink.extend([None] * len(wavs))
                return texts
            # Word timestamps: one forward, then greedy text and per-piece
            # argmax ids from the same logits. The argmax is one batched D2H
            # copy, sliced per piece on the CPU.
            logits, lens = asr._forward(wavs, streaming, left_chunks)
            best = logits.argmax(-1).cpu().numpy()
            lp_all = _log_probs(logits)
            texts: list[str] = []
            for index in range(len(wavs)):
                ids = best[index, : int(lens[index])]
                sink.append(ids)
                if stats_sink is not None:
                    stats_sink.append(_piece_stats(lp_all[index, : int(lens[index])]))
                texts.append(asr.decode_units(_greedy_ids(ids)))
            return texts

        logits, lens = asr._forward(wavs, streaming, left_chunks)
        if sink is not None:
            best = logits.argmax(-1).cpu().numpy()
            for index in range(len(wavs)):
                sink.append(best[index, : int(lens[index])])
        log_probs = _log_probs(logits)
        if stats_sink is not None:
            for index in range(len(wavs)):
                stats_sink.append(_piece_stats(log_probs[index, : int(lens[index])]))

        def decode_one(index: int) -> str:
            lp = log_probs[index, : int(lens[index])]
            piece = wavs[index]
            peak_rms = (
                float(np.sqrt(np.mean(piece.astype(np.float64) ** 2)))
                if piece.size
                else 0.0
            )
            if _is_phantom(lp, peak_rms):
                # Near-silent background noise: drop the hallucinated word.
                return ""
            bias = bias_list[index] if bias_list is not None else None
            beam_text = asr.decode_units(
                decoder.decode(lp, beam_width=beam_width, bias_words=bias)
            )
            # Confidence-gated LM: when beam search drops the opening word the
            # greedy CTC read kept, re-decode with an attenuated alpha. The gate
            # is an absolute CTC-confidence floor, not a comparison against the
            # piece's non-blank mean: a loud main voice inflates that mean, so a
            # quiet but real "alo" never cleared the old relative gate. alpha and
            # the bias words are per-call arguments, so the shared decoder is
            # never mutated and pool threads never race. A piece with no vocab
            # axis (test doubles) or no frames carries no acoustic confidence to
            # read, so the beam result stands.
            if lp.ndim != 2 or lp.shape[0] == 0:
                return beam_text
            argmax = lp.argmax(-1)
            greedy_text = asr.decode_units(_greedy_ids(argmax))
            g_words = greedy_text.split()
            b_words = beam_text.split()
            # True BOS deletion: the beam dropped the opening word and kept the
            # rest (or dropped everything for a one-word greedy read). A benign
            # spelling substitution ("ốc" -> "ông") is not a deletion.
            bos_deleted = (
                len(g_words) >= 2 and bool(b_words) and b_words[0] == g_words[1]
            ) or (len(g_words) == 1 and not b_words)
            lead_conf = _leading_word_confidence(argmax, lp)
            if bos_deleted and lead_conf >= LEAD_RESUME_FLOOR:
                # VieGem-calibrated BOS protection: halve the LM weight, capped
                # at 0.2, in one thread-safe per-call decode. The immutable C++
                # LM state is shared, quan_transcribe/lm.py stays untouched.
                base_alpha = decoder.base.alpha
                retry_alpha = min(base_alpha * 0.5, 0.2)
                proxy_text = asr.decode_units(
                    decoder.decode(
                        lp, beam_width=beam_width, alpha=retry_alpha, bias_words=bias
                    )
                )
                p_words = proxy_text.split()
                still_deleted = (
                    len(g_words) >= 2 and bool(p_words) and p_words[0] == g_words[1]
                ) or (len(g_words) == 1 and not p_words)
                if not still_deleted:
                    return proxy_text
                # The encoder saw the opening word and the beam still dropped it
                # even with the LM weight halved: the CTC read is the authority,
                # so keep the greedy text instead of the beam's deletion.
                return greedy_text
            return beam_text

        return _Deferred([partial(decode_one, index) for index in range(len(wavs))])

    def _run_forward(
        self, wavs: list[np.ndarray], streaming: bool, left_chunks: int | None
    ) -> tuple[Any, Any]:
        """GPU forward for a batch of live window steps. Model thread only."""
        asr = self._asr
        if asr is None:  # pragma: no cover - guarded by load() before enqueue
            raise EngineNotReady("the model is not loaded")
        if streaming:
            stager = self._ensure_stager(asr)
            if stager is not None and stager.enabled:
                return self._forward_pinned(asr, wavs, streaming, left_chunks, stager)
        return asr._forward(wavs, streaming, left_chunks)

    def _ensure_stager(self, asr: Any) -> PinnedStager | None:
        """Create the pinned live buffer on first use, sized for one window."""
        if self._stager is None:
            window_chunks = (self.settings.left_chunks or 8) + 2
            self._stager = PinnedStager(window_chunks * round(0.48 * SAMPLE_RATE))
        if not self._stager.enabled:
            self._stager.ensure(asr.device)
        return self._stager

    def _forward_pinned(
        self,
        asr: Any,
        wavs: list[np.ndarray],
        streaming: bool,
        left_chunks: int | None,
        stager: PinnedStager,
    ) -> tuple[Any, Any]:
        """Live forward staged through the pinned buffer (non-blocking H2D).

        Mirrors ``QuanTranscribe._forward`` but copies the padded window through
        the engine-owned pinned buffer instead of a pageable ``wav.to(device)``,
        which removes the copy stall on the live path.
        """
        import torch

        wav, lens = stager.stage(wavs, asr.device)
        device_type = getattr(asr.device, "type", asr.device)
        on_cuda = device_type == "cuda"
        with torch.autocast(device_type, dtype=torch.bfloat16, enabled=on_cuda):
            return asr.model(wav, lens, streaming, left_chunks)

    def _decode_pieces(
        self,
        pieces: list[np.ndarray],
        streaming: bool,
        left_chunks: int | None,
        *,
        use_lm: bool | None = None,
        beam_width: int | None = None,
    ) -> list[str]:
        """Decode pieces, letting the core coalesce them with other work."""
        asr = self._asr
        if asr is None:
            raise EngineNotReady("the model is not loaded")
        core = self._ensure_core()
        decoder = self._decoder(use_lm)
        # Beam search is CPU-bound and dominates on a GPU, so an unsupported
        # request is worth warning about rather than ignoring.
        if decoder is not None and streaming:
            logger.debug(
                "beam search is applied per streaming utterance; on GPU this "
                "is usually the bottleneck"
            )
        beam_width = beam_width or self.settings.beam_width

        # The decoder has to be part of both the grouping key and the context,
        # so that greedy and beam pieces never share a launch.
        signature = (bool(streaming), left_chunks, id(decoder), beam_width)
        context = (bool(streaming), left_chunks, decoder, beam_width)
        return core.submit_bulk(pieces, signature, context)

    def _vad_detector(self) -> VAD | None:
        """The shared VAD, or ``None`` when VAD is disabled.

        Created once and reused so the Silero model is loaded a single time.
        A load failure (the ``vad`` extra is not installed) is fatal here rather
        than silent: it is a configuration error, and the caller catches it and
        falls back to energy-based splitting for the request.
        """
        if not self.settings.use_vad:
            return None
        if self._vad is None:
            self._vad = VAD(self.settings.vad)
        return self._vad

    def _vad_for(self, override: VadConfig | None) -> VAD | None:
        """The deployment VAD, or a per-request one built from ``override``.

        A request that negotiated ``chunking_strategy={"type": "server_vad",
        ...}`` gets its own :class:`VAD` for this request only. It borrows the
        shared stateful backend (the pooled Silero/TEN sessions, loaded lazily)
        instead of loading a second model, and never mutates ``self._vad.config``
        or the global settings, so two concurrent requests with different
        strategies stay isolated.
        """
        base = self._vad_detector()
        if override is None:
            return base
        if base is None:
            # VAD is off at the deployment level, but this request negotiated
            # explicit server_vad settings: build the detector once and reuse it
            # for later overrides too.
            base = VAD(self.settings.vad)
            self._vad = base
        per_request = VAD(override)
        per_request._stateful = base.stateful()
        return per_request

    def _diarizer_backend(self) -> Diarizer:
        if self._diarizer is None:
            self._diarizer = from_settings(self.settings)
        return self._diarizer

    def _lead_in_samples(self) -> int:
        """Left-context samples the adaptive lead-in gives every piece.

        Derived from the checkpoint's own geometry — ``chunk_frames /
        frame_rate`` seconds from ``config.json`` — not a hardcoded constant, so
        any QuanCTC / EmbeddingGemma-2 checkpoint gets its real encoder chunk as
        lead-in. Cached after the first call; falls back to one 0.48 s chunk when
        the geometry cannot be read.
        """
        if self._lead_in is not None:
            return self._lead_in
        from .config import CheckpointIdentity

        identity = CheckpointIdentity.from_path(self.settings.model_path)
        chunk_frames = identity.chunk_frames or 12
        frame_rate = identity.frame_rate or 25
        self._lead_in = round(chunk_frames / frame_rate * SAMPLE_RATE)
        return self._lead_in

    def _regions_for(
        self, wav: np.ndarray, vad: VAD | None = None
    ) -> list[tuple[int, int]] | None:
        """VAD speech ranges to decode, or ``None`` to use the whole waveform.

        ``None`` is returned both when VAD is off and when it fails, so a broken
        VAD degrades to the pre-VAD behaviour instead of failing the request.
        When trimming is off the ranges still cover the whole waveform (cut at
        every speech boundary), which keeps the transcript identical to a
        VAD-less run while giving the splitter real pauses to cut on.
        """
        vad = vad if vad is not None else self._vad_detector()
        if vad is None:
            return None
        try:
            return vad.regions(wav, keep_silence=not vad.trim_silence)
        except Exception:
            logger.warning(
                "voice activity detection failed; decoding all audio", exc_info=True
            )
            return None

    def transcribe_job(
        self,
        wav: np.ndarray,
        *,
        streaming: bool = False,
        left_chunks: int | None = None,
        chunk_seconds: float | None = None,
        use_lm: bool | None = None,
        beam_width: int | None = None,
        diarize: bool | None = None,
        word_ts: bool = False,
        vad_override: VadConfig | None = None,
        prompt: str | None = None,
    ) -> tuple[BulkSubmission, list[tuple[int, int]]]:
        """Cut ``wav`` into pieces and enqueue them, without blocking.

        Returns the submission handle (so the caller can cancel it when the
        client disconnects) and the piece offsets, which ``finish_transcribe``
        needs to build timestamped segments. ``word_ts`` asks for per-piece
        frame argmax ids so ``finish_transcribe`` can map units to words.
        ``vad_override`` applies one request's negotiated ``chunking_strategy``
        to this request's VAD only. ``prompt`` is the OpenAI context field,
        turned into per-piece bias words for the CTC beam (it never enters the
        decode signature, so pieces with different prompts still coalesce).
        """
        self.load()
        # Quiet / low-gain recordings get a capped loudness boost before VAD and
        # padding so soft onsets are not swallowed; normal-volume audio passes
        # through untouched.
        wav = normalize_loudness(wav)
        regions = self._regions_for(wav, self._vad_for(vad_override))
        pieces_and_offsets = split_with_offsets(
            wav, chunk_seconds or self.settings.chunk_seconds, regions=regions
        )
        if not pieces_and_offsets:
            return _EmptySubmission(), []

        lead = self._lead_in_samples()
        pieces = []
        offsets = []
        for sample, start, end in pieces_and_offsets:
            padded, lead_added = pad_for_decode(sample, start, end, lead_samples=lead)
            pieces.append(padded)
            # The third offset element is the lead-in padding, so word
            # timestamps can subtract it and stay in the source timeline.
            offsets.append((start, end, lead_added))
        asr = self._asr
        if asr is None:  # pragma: no cover - guarded by load()
            raise EngineNotReady("the model is not loaded")
        core = self._ensure_core()
        decoder = self._decoder(use_lm)
        beam_width = beam_width or self.settings.beam_width
        # word_ts is part of the signature so word-timestamp pieces only
        # coalesce with other word-timestamp pieces, never with plain ones.
        signature = (
            bool(streaming),
            left_chunks,
            id(decoder),
            beam_width,
            bool(word_ts),
        )
        context = (
            bool(streaming),
            left_chunks,
            decoder,
            beam_width,
            bool(word_ts),
            extract_bias_words(prompt),
        )
        submission = core.submit_bulk_job(pieces, signature, context)
        return submission, offsets

    def finish_transcribe(
        self,
        submission: BulkSubmission,
        wav: np.ndarray,
        offsets: list[tuple[int, int]],
        *,
        diarize: bool | None = None,
    ) -> list[Segment]:
        """Collect a submission's texts and build timestamped segments."""
        started = time.time()
        texts = submission.result()
        ids = submission.ids()
        stats = submission.stats()
        self._record(len(wav) / SAMPLE_RATE, time.time() - started)
        segments = build_segments(texts, offsets)
        # Confidence metadata is per piece and aligns 1:1 with the segments
        # build_segments produced (one segment per piece, empty text included).
        if stats is not None:
            for segment, piece_stats in zip(segments, stats, strict=False):
                if piece_stats is not None:
                    segment.avg_logprob, segment.no_speech_prob = piece_stats
        if ids is not None:
            self._attach_words(segments, offsets, ids)
        if diarize is None:
            diarize = self.settings.diarization_enabled
        if diarize:
            segments = self._diarizer_backend().assign(wav, segments)
        return segments

    def _attach_words(
        self,
        segments: list[Segment],
        offsets: list[tuple[int, int]],
        ids: list[list[int] | None],
    ) -> None:
        """Map each piece's frame argmax to absolute word spans, in place.

        ``word_timestamps`` returns times relative to the piece; adding the
        piece's start offset makes them absolute in the source file. Words are
        metadata: they never edit ``Segment.text``.
        """
        asr = self._asr
        decode_units = getattr(asr, "decode_units", None) if asr is not None else None
        if decode_units is None:
            return
        # The library's decode_units strips the leading boundary off every
        # piece, so word boundaries would vanish. When the checkpoint carries
        # its own tokenizer, decode each unit raw and keep the boundary.
        tokenizer = getattr(asr, "tokenizer", None)
        gemma_ids = getattr(asr, "gemma_ids", None)
        if tokenizer is not None and gemma_ids is not None:

            def decode_units(unit_ids: list[int]) -> str:
                return tokenizer.decode([gemma_ids[u - 2] for u in unit_ids if u >= 2])

        for segment, offset, piece_ids in zip(segments, offsets, ids, strict=False):
            if piece_ids is None:
                continue
            start = offset[0]
            end = offset[1]
            # pad_for_decode prepended `lead` samples of left context; word
            # times are relative to the padded piece, so subtract the lead to
            # land them back on the source timeline. Clamp every span into the
            # piece's own [start, end]: a CTC token inside the lead-in halo
            # would otherwise produce a negative timestamp.
            lead = offset[2] if len(offset) > 2 else 0
            base = (start - lead) / SAMPLE_RATE
            piece_start_s = start / SAMPLE_RATE
            piece_end_s = end / SAMPLE_RATE
            words = [
                Word(
                    w.text,
                    max(piece_start_s, min(piece_end_s, w.start + base)),
                    max(
                        piece_start_s,
                        min(piece_end_s, w.end + base),
                    ),
                )
                for w in word_timestamps(piece_ids, decode_units)
            ]
            # Causal-delay compensation: a CTC spike lags the true onset by one
            # frame. Pull each word's start back one frame when that stays
            # strictly inside the piece and does not overlap the previous word
            # (prev.end <= cur.start), so spans never cross or go negative.
            prev_end = piece_start_s
            for w in words:
                shifted = w.start - FRAME_SECONDS
                if shifted >= piece_start_s and shifted >= prev_end and shifted < w.end:
                    w.start = shifted
                prev_end = max(prev_end, w.end)
            segment.words = words

    def transcribe(
        self,
        wav: np.ndarray,
        *,
        streaming: bool = False,
        left_chunks: int | None = None,
        chunk_seconds: float | None = None,
        use_lm: bool | None = None,
        beam_width: int | None = None,
        diarize: bool | None = None,
        word_ts: bool = False,
        vad_override: VadConfig | None = None,
        prompt: str | None = None,
    ) -> list[Segment]:
        """Transcribe a full waveform and return timestamped segments.

        The waveform is cut at quiet points exactly like the upstream
        ``transcribe()`` does, but we keep the offsets so the response can carry
        real timestamps. When VAD is on, the cuts land on speech boundaries
        instead and silence is (optionally) never decoded.
        """
        submission, offsets = self.transcribe_job(
            wav,
            streaming=streaming,
            left_chunks=left_chunks,
            chunk_seconds=chunk_seconds,
            use_lm=use_lm,
            beam_width=beam_width,
            word_ts=word_ts,
            vad_override=vad_override,
            prompt=prompt,
        )
        return self.finish_transcribe(submission, wav, offsets, diarize=diarize)

    def iter_stream(
        self,
        wav: np.ndarray,
        *,
        left_chunks: int | None = None,
        step_seconds: float | None = None,
        chunk_seconds: float | None = None,
        use_lm: bool | None = None,
        beam_width: int | None = None,
        diarize: bool | None = None,
    ) -> Iterator[StreamEvent]:
        """Replay a whole file through the streaming decoder, step by step.

        This is what a streaming deployment would emit: an utterance in progress
        is re-decoded every step, finished utterances are decoded once more with
        full context, and only the newest words can still change.
        """
        self.load()
        step_seconds = step_seconds or self.settings.stream_step_seconds
        step = max(1, round(step_seconds * SAMPLE_RATE))
        step_seconds = step / SAMPLE_RATE

        session = self._new_live_session(left_chunks, chunk_seconds, use_lm, beam_width)
        total = len(wav)
        consumed = 0
        last_end = 0.0
        started = time.time()

        # Each step is scheduled independently on the model thread, so a long
        # SSE stream is a sequence of short live steps at the ``replay``
        # priority: they never queue level with a live WebSocket microphone, and
        # they batch with each other instead of one job per step.
        while consumed < total:
            block = wav[consumed : consumed + step]
            consumed += len(block)
            now = consumed / SAMPLE_RATE
            vad_state = self._vad_state_for(session, block)
            finals, partial = self._session_step(
                session, block, vad_state, priority="replay"
            )
            for final in finals:
                yield StreamEvent("final", final, last_end, now)
                last_end = now
            if partial:
                yield StreamEvent("partial", partial, last_end, now)

        tail = self._submit(session.flush)
        if tail:
            yield StreamEvent("final", tail, last_end, total / SAMPLE_RATE)

        self._record(total / SAMPLE_RATE, time.time() - started)
        yield StreamEvent("done", "", last_end, total / SAMPLE_RATE)

    def _vad_state_for(
        self, session: LiveSession, block: np.ndarray
    ) -> tuple[bool, float] | None:
        """Run the streaming VAD on the caller thread, before the GPU submit.

        The VAD never runs inside the model thread, so a decode is never
        blocked by voice activity detection. Returns ``None`` when the session
        has no streaming VAD, leaving the session to its energy fallback.
        """
        if session.svad is None:
            return None
        session.svad.process_frame(block)
        return (session.svad.has_speech, session.svad.silence_s)

    def _session_step(
        self,
        session: LiveSession,
        block: np.ndarray,
        vad_state: tuple[bool, float] | None = None,
        priority: str = "realtime",
    ) -> tuple[list[str], str]:
        """Advance a live session by one block, as one live step.

        ``LiveSession.prepare`` (buffer + hard cut) and ``commit`` (freeze +
        endpoint) are split so the scheduler can batch the window forward
        passes of several concurrent sessions into one launch. The step is
        submitted at the given priority: ``realtime`` for a WebSocket microphone,
        ``replay`` for an SSE file replay, so a ten-minute file never queues
        level with a live microphone.
        """
        asr = self._asr
        step = _LiveStep(
            session=session,
            block=block,
            vad_state=vad_state,
            signature=(True, session.left_chunks),
            left_chunks=session.left_chunks,
            chunk_frames=session.chunk_frames,
            decode_units=asr.decode_units if asr is not None else None,
        )
        return self._ensure_core().submit_live(step, priority)

    def stream_segments(
        self,
        wav: np.ndarray,
        *,
        left_chunks: int | None = None,
        step_seconds: float | None = None,
        use_lm: bool | None = None,
        beam_width: int | None = None,
    ) -> list[Segment]:
        """Convenience wrapper: consume :meth:`iter_stream` into final segments."""
        segments: list[Segment] = []
        for event in self.iter_stream(
            wav,
            left_chunks=left_chunks,
            step_seconds=step_seconds,
            use_lm=use_lm,
            beam_width=beam_width,
        ):
            if event.kind == "final" and event.text:
                segments.append(
                    Segment(text=event.text, start=event.start, end=event.end)
                )
        return segments

    # -- live sessions -------------------------------------------------------

    def _new_live_session(
        self,
        left_chunks: int | None,
        chunk_seconds: float | None = None,
        use_lm: bool | None = None,
        beam_width: int | None = None,
        *,
        vad_config: VadConfig | None = None,
        manual_commit: bool = False,
    ) -> LiveSession:
        self.load()
        decoder = self._decoder(use_lm)
        beam_width = beam_width or self.settings.beam_width
        stream_vad = None
        # A negotiated turn detection (realtime ``session.update``) gets a
        # StreamVAD even when the deployment left USE_VAD off, so the client's
        # threshold and silence settings apply to this session only.
        if vad_config is not None or self.settings.use_vad:
            vad = self._vad_detector()
            if vad is not None:
                # Share the loaded stateful model: live streams borrow sessions
                # from its pool instead of loading one model per connection.
                stream_vad = StreamVAD(vad_config or vad.config, backend=vad.stateful())
        return LiveSession(
            self,
            left_chunks=left_chunks
            if left_chunks is not None
            else self.settings.left_chunks,
            endpoint_s=(
                vad_config.min_silence_ms / 1000.0
                if vad_config is not None
                else self.settings.endpoint_s
            ),
            max_utterance_s=chunk_seconds or self.settings.max_utterance_s,
            beam_width=beam_width,
            decoder=decoder,
            stream_vad=stream_vad,
            manual_commit=manual_commit,
        )

    def new_live_session(
        self,
        left_chunks: int | None = None,
        chunk_seconds: float | None = None,
        use_lm: bool | None = None,
        beam_width: int | None = None,
        diarize: bool | None = None,
        vad_config: VadConfig | None = None,
        manual_commit: bool = False,
    ) -> LiveStream:
        return LiveStream(
            self,
            left_chunks,
            chunk_seconds,
            use_lm,
            beam_width,
            diarize,
            vad_config=vad_config,
            manual_commit=manual_commit,
        )

    # -- bookkeeping ---------------------------------------------------------

    def _record(
        self, audio_seconds: float, decode_seconds: float, success: bool = True
    ) -> None:
        self.requests += 1
        if success:
            self.requests_success += 1
        else:
            self.requests_failed += 1
        self.audio_seconds += audio_seconds
        self.decode_seconds += decode_seconds

    def record_failure(self) -> None:
        """Record an error/failed request."""
        self.requests += 1
        self.requests_failed += 1

    def close(self) -> None:
        core, self._core = self._core, None
        if core is not None:
            # Stop the model thread first: it is the only owner of the model, so
            # once it has drained there is no forward pass in flight to race the
            # teardown below.
            core.stop(self.settings.shutdown_drain_seconds)
        self._asr = None
        try:  # pragma: no cover - only meaningful on CUDA
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            # torch is always present in the image; a missing import here just
            # means there is no CUDA cache to release.
            pass


class _EmptySubmission(BulkSubmission):
    """A submission for a waveform with no pieces: nothing was enqueued."""

    def __init__(self) -> None:
        super().__init__(None, None)  # type: ignore[arg-type]

    def result(self) -> list[str]:
        return []


class LiveStream:
    """A push-based live stream, used by the WebSocket endpoint.

    Feed 16 kHz mono float32 audio with :meth:`accept` and read back the events
    the server should forward. Every model call goes through the engine core as
    interactive work, so a live session preempts bulk transcription instead of
    waiting behind it.
    """

    def __init__(
        self,
        engine: TranscriptionEngine,
        left_chunks: int | None = None,
        chunk_seconds: float | None = None,
        use_lm: bool | None = None,
        beam_width: int | None = None,
        diarize: bool | None = None,
        vad_config: VadConfig | None = None,
        manual_commit: bool = False,
    ):
        self.engine = engine
        self.left_chunks = (
            left_chunks if left_chunks is not None else engine.settings.left_chunks
        )
        self.chunk_seconds = chunk_seconds
        self.use_lm = use_lm
        self.beam_width = beam_width
        self.diarize = (
            diarize if diarize is not None else engine.settings.diarization_enabled
        )
        #: Negotiated turn-detection settings for this stream only. ``None``
        #: means "deployment default"; a value is applied at session creation
        #: and live-updated by :meth:`update_config`. Never written back to
        #: ``engine.settings``.
        self.vad_config = vad_config
        #: ``True`` when the client set ``turn_detection: null``: only an
        #: explicit :meth:`commit` (or the hard cut) ends the utterance.
        self.manual_commit = manual_commit
        self._session: LiveSession | None = None
        self._pending = np.zeros(0, dtype=np.float32)
        self._consumed = 0
        self._last_end = 0.0
        self._closed = False
        # Per-session speaker clustering: one centroid state for this whole
        # stream, so its finals get consistent labels instead of all SPEAKER_00.
        self._diarizer: SessionDiarizer | None = None
        if self.diarize:
            backend = engine._diarizer_backend()
            if isinstance(backend, OnnxDiarizer):
                self._diarizer = SessionDiarizer(backend)

    def _make_session(self) -> LiveSession:
        return self.engine._new_live_session(
            self.left_chunks,
            self.chunk_seconds,
            self.use_lm,
            self.beam_width,
            vad_config=self.vad_config,
            manual_commit=self.manual_commit,
        )

    @property
    def partial(self) -> str:
        return self._session.partial if self._session is not None else ""

    @property
    def consumed_seconds(self) -> float:
        return self._consumed / SAMPLE_RATE

    def accept(self, samples: np.ndarray) -> list[StreamEvent]:
        """Add audio and return the events produced by this step."""
        if self._closed:
            raise RuntimeError("the stream is closed")

        block = np.asarray(samples, dtype=np.float32).reshape(-1)
        if block.size == 0:
            return []

        self._pending = np.concatenate([self._pending, block])
        step = max(
            1,
            round(self.engine.settings.stream_step_seconds * SAMPLE_RATE),
        )
        if self._pending.size < step:
            return []

        if self._session is None:
            self._session = self._make_session()

        audio = self._pending
        self._consumed += audio.size
        now = self._consumed / SAMPLE_RATE

        # The streaming VAD runs on this (caller) thread, before the GPU submit,
        # so a decode is never blocked by voice activity detection.
        vad_state = self.engine._vad_state_for(self._session, audio)
        try:
            finals, partial = self.engine._session_step(
                self._session, audio, vad_state, priority="realtime"
            )
        except EngineBusyError:
            # Shed rather than block: put the audio back so the next frame
            # retries it together with whatever arrives, instead of dropping a
            # chunk of the user's speech. The byte counter stays advanced, so
            # the cap on received audio is unaffected.
            self._pending = audio
            self._consumed -= audio.size
            raise
        self._pending = np.zeros(0, dtype=np.float32)

        events: list[StreamEvent] = []
        for final in finals:
            speaker = None
            if self._diarizer is not None and self._session is not None:
                speaker = self._diarizer.identify(self._session.last_final_audio)
            events.append(
                StreamEvent(
                    "final", final, self._last_end, now, speaker=speaker or None
                )
            )
            self._last_end = now
        if partial:
            events.append(StreamEvent("partial", partial, self._last_end, now))
        return events

    def flush(self) -> str:
        """Finish the utterance in progress and close the stream (terminal).

        The sub-step tail is pushed into the session before flushing, so the
        last few hundred milliseconds and any finals emitted during that step
        are never dropped. A flush before the first decoding step runs
        interactively under the caller's context.
        """
        return self._finish(closing=True)

    def commit(self) -> str:
        """Finish the current utterance and keep the stream open.

        Same decode path as :meth:`flush`, but the stream stays usable: a
        second ``input_audio_buffer.commit`` on the same WebSocket starts the
        next turn instead of raising ``the stream is closed``.
        """
        return self._finish(closing=False)

    def _finish(self, closing: bool) -> str:
        if self._closed:
            return ""
        if self._session is None:
            # Too short to have reached a decoding step; decode it directly.
            if self._pending.size == 0:
                if closing:
                    self._closed = True
                return ""
            pending = self._pending
            self._pending = np.zeros(0, dtype=np.float32)
            self._consumed += pending.size
            segments = self.engine.transcribe(
                pending,
                streaming=False,
                chunk_seconds=self.chunk_seconds,
                use_lm=self.use_lm,
                beam_width=self.beam_width,
            )
            if closing:
                self._closed = True
            if not segments:
                # Below MIN_PIECE_SECONDS nothing decodes, and that is not an
                # error: a client may flush after 50 ms of silence.
                return ""
            return segments[0].text

        pending = self._pending
        self._pending = np.zeros(0, dtype=np.float32)
        parts: list[str] = []

        def finish() -> str:
            text = ""
            if pending.size > 0:
                self._consumed += pending.size
                finals, _ = self._session.accept(pending)
                parts.extend(t for t in finals if t.strip())
            text = self._session.flush()
            return text

        text = self.engine._submit(finish)
        if closing:
            self._closed = True
        joined = " ".join(p for p in parts if p).strip()
        if joined and text:
            return f"{joined} {text}".strip()
        return joined or text

    def clear(self) -> None:
        """Discard buffered audio and reset the session's window and VAD state.

        Backs ``input_audio_buffer.clear``: anything not yet decoded is dropped,
        the live window, frozen head and streaming VAD all start over, and the
        next ``commit`` sees only audio appended after the clear.
        """
        self._pending = np.zeros(0, dtype=np.float32)
        if self._session is not None:
            self._session._reset_window()

    def update_config(
        self,
        *,
        threshold: float | None = None,
        prefix_padding_ms: int | None = None,
        silence_duration_ms: int | None = None,
        manual_commit: bool = False,
    ) -> None:
        """Apply negotiated turn-detection settings to this stream only.

        Called from the realtime ``session.update`` handler. The settings land
        on this stream's :class:`LiveSession` (endpoint patience, streaming VAD
        thresholds) and on the config used when the session is created; they
        never touch ``engine.settings`` or another stream's session.
        """
        self.manual_commit = manual_commit
        if not manual_commit:
            base = self.vad_config or self.engine.settings.vad
            self.vad_config = replace(
                base,
                threshold=threshold if threshold is not None else base.threshold,
                speech_pad_ms=(
                    prefix_padding_ms
                    if prefix_padding_ms is not None
                    else base.speech_pad_ms
                ),
                min_silence_ms=(
                    silence_duration_ms
                    if silence_duration_ms is not None
                    else base.min_silence_ms
                ),
            )
        session = self._session
        if session is None:
            return
        session.manual_commit = manual_commit
        if manual_commit:
            return
        assert self.vad_config is not None
        session.endpoint_s = self.vad_config.min_silence_ms / 1000.0
        if session.svad is None:
            vad = self.engine._vad_detector()
            session.svad = StreamVAD(
                self.vad_config, backend=vad.stateful() if vad is not None else None
            )
        else:
            session.svad.config = self.vad_config

    def close(self) -> None:
        self._closed = True
        self._session = None
        self._pending = np.zeros(0, dtype=np.float32)
        if self._diarizer is not None:
            self._diarizer.reset()
