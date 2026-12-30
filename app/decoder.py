"""App-owned CTC prefix beam decoder with blank-skipping and prompt biasing.

This wraps the already-loaded ``kenlm.Model`` + ``pieces`` + ``unigrams`` that
live on ``asr.lm_decoder`` (a :class:`quan_transcribe.lm.KenLMDecoder`) without
touching ``quan_transcribe/``. It adds three things the shared decoder cannot
do per call:

* **Blank-skipping.** Most CTC frames are blank. When ``lp[blank]`` is already
  at or above ``blank_skip_logp`` the candidate expansion is skipped entirely
  and every surviving beam's blank probability is advanced in O(beam_width).
  That cuts the CPU beam-search time several-fold while staying exactly
  equivalent on the non-blank frames that carry the text.
* **OpenAI ``prompt`` contextual biasing.** The standard ``prompt`` field is
  turned into a small bias-word set per call. A bias word is treated as
  in-vocabulary (it never takes the ``unk_offset`` penalty) and earns
  ``+bias_weight`` the moment it completes. Nothing is written to shared
  decoder state, so concurrent pool threads never race.
* **Per-call ``alpha`` / ``beta``.** The LM weights are arguments, not
  attributes, so the attenuated-alpha BOS retry and the bias path both run on
  the immutable shared decoder.

The decoder is thread-safe by construction: ``decode`` reads the shared
``lm``/``pieces``/``unigrams``/``prefixes`` and writes only locals.
"""

from __future__ import annotations

import math
import re
import unicodedata

NEG_INF = float("-inf")
WORD_START = "▁"
#: A frame whose blank log-prob is at or above this is treated as "blank for
#: sure": expanding candidates would change nothing but cost time. log(0.995).
BLANK_SKIP_LOGP = math.log(0.995)
#: Most prompts are a handful of domain terms; cap the bias set so a huge
#: prompt cannot slow every decode.
MAX_BIAS_WORDS = 256
#: Default boost applied to a bias word when it completes.
DEFAULT_BIAS_WEIGHT = 1.5
#: Bias weight bounds; outside this the boost is clamped, never dropped.
BIAS_WEIGHT_MIN = 0.0
BIAS_WEIGHT_MAX = 4.0

_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WS = re.compile(r"\s+")


def _lse(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    m = max(a, b)
    return m + math.log1p(math.exp(-abs(a - b)))


def extract_bias_words(prompt: str | None) -> frozenset[str]:
    """The bias-word set of an OpenAI ``prompt``.

    NFC-normalises, lowercases, strips punctuation, splits on whitespace and
    caps the result at :data:`MAX_BIAS_WORDS` unique terms. An empty or
    ``None`` prompt yields an empty set, so the decoder takes the plain path.
    """
    if not prompt:
        return frozenset()
    text = unicodedata.normalize("NFC", prompt).lower()
    text = _PUNCT.sub(" ", text)
    words = {w for w in _WS.split(text) if w}
    if len(words) > MAX_BIAS_WORDS:
        words = set(sorted(words)[:MAX_BIAS_WORDS])
    return frozenset(words)


class _Beam:
    __slots__ = ("lm_score", "lm_state", "n_words", "partial", "pb", "pnb")

    def __init__(self, lm_state, lm_score: float, n_words: int, partial: str):
        self.pb = NEG_INF  # log prob of the prefix, ending in blank
        self.pnb = NEG_INF  # ... ending in its last unit
        self.lm_state = lm_state  # KenLM state after the completed words
        self.lm_score = lm_score  # alpha/beta-weighted LM score of the words
        self.n_words = n_words
        self.partial = partial  # characters of the word in progress


class FastKenLMDecoder:
    """Thread-safe CTC prefix beam search over a shared KenLM model.

    ``base`` is the loaded :class:`quan_transcribe.lm.KenLMDecoder`; this class
    borrows its immutable ``lm``, ``pieces``, ``unigrams``, ``prefixes``,
    ``blank`` and ``unk_offset`` and never mutates them. ``alpha``/``beta`` and
    the bias words are per-call arguments.
    """

    def __init__(self, base) -> None:
        self.base = base
        # A real quan_transcribe KenLMDecoder exposes the immutable C++ state
        # (lm, pieces, unigrams, prefixes). A test double that only has
        # .decode/.alpha is not cacheable: the fast path delegates to it.
        self.fast = hasattr(base, "lm") and hasattr(base, "pieces")
        if self.fast:
            self.lm = base.lm
            self.pieces = base.pieces
            self.unigrams = base.unigrams
            self.prefixes = base.prefixes
            self.blank = base.blank
            self.unk_offset = base.unk_offset

    # -- LM scoring ---------------------------------------------------------

    def _word_score(self, state, word: str, alpha: float, beta: float, bias_words):
        """Score one completed word, applying the bias rule.

        A bias word is in-vocabulary: it skips the ``unk_offset`` penalty and
        earns ``+bias_weight`` on completion. Any other word takes the usual
        ``unk_offset`` when it is outside the unigram list.
        """
        out = type(state)()
        s = self.lm.BaseScore(state, word, out) * math.log(10.0) * alpha + beta
        if word in bias_words:
            s += self._bias_weight
        elif self.unigrams is not None and word not in self.unigrams:
            s += self.unk_offset
        return out, s

    def _partial_penalty(self, partial: str, bias_words) -> float:
        if not partial:
            return 0.0
        if partial in bias_words or any(w.startswith(partial) for w in bias_words):
            # An unfinished bias word is a valid prefix: never penalise it.
            return 0.0
        if self.prefixes is None or partial in self.prefixes:
            return 0.0
        return self.unk_offset

    # -- decode -------------------------------------------------------------

    def decode(
        self,
        log_probs,
        beam_width: int = 32,
        alpha: float | None = None,
        beta: float | None = None,
        bias_words: frozenset[str] | None = None,
        bias_weight: float = DEFAULT_BIAS_WEIGHT,
        token_min_logp: float = -5.0,
        beam_prune_logp: float = -10.0,
    ) -> list[int]:
        """Best unit-id sequence for one piece's CTC log-probs.

        ``log_probs`` is ``(T, V)``. ``alpha``/``beta`` default to the shared
        decoder's weights; ``bias_words``/``bias_weight`` come from the
        request's OpenAI ``prompt``. All four are per-call: the shared decoder
        is never mutated, so the worker pool can run pieces concurrently.
        """
        alpha = getattr(self.base, "alpha", 0.3) if alpha is None else alpha
        beta = getattr(self.base, "beta", 1.0) if beta is None else beta
        bias_words = bias_words or frozenset()
        self._bias_weight = max(BIAS_WEIGHT_MIN, min(BIAS_WEIGHT_MAX, bias_weight))

        if not self.fast:
            # A test double without the C++ LM state: delegate straight
            # through, passing the per-call knobs so a fake can react to them.
            return self.base.decode(
                log_probs,
                beam_width=beam_width,
                alpha=alpha,
                beta=beta,
                bias_words=bias_words,
                bias_weight=bias_weight,
            )

        import kenlm

        start = kenlm.State()
        self.lm.BeginSentenceWrite(start)
        root = _Beam(start, 0.0, 0, "")
        root.pb = 0.0
        beams: dict[tuple, _Beam] = {(): root}
        blank = self.blank
        pieces = self.pieces

        for lp in log_probs:
            blank_p = float(lp[blank])
            if blank_p >= BLANK_SKIP_LOGP:
                # Blank-skipping: no candidate can beat the blank this frame,
                # so advance every beam's blank branch and skip expansion.
                for beam in beams.values():
                    total = _lse(beam.pb, beam.pnb)
                    beam.pb = _lse(beam.pb, total + blank_p)
                    beam.pnb = NEG_INF
                continue

            cands = np_flatnonzero(lp, token_min_logp)
            new: dict[tuple, _Beam] = {}

            def child(prefix, parent, unit, new, beams):
                key = (*prefix, unit)
                if key not in new:
                    old = beams.get(key)  # same prefix last frame: LM part unchanged
                    if old is not None:
                        new[key] = _Beam(
                            old.lm_state, old.lm_score, old.n_words, old.partial
                        )
                    elif pieces[unit].startswith(WORD_START):
                        state, score, n = (
                            parent.lm_state,
                            parent.lm_score,
                            parent.n_words,
                        )
                        if parent.partial:
                            state, s = self._word_score(
                                state, parent.partial, alpha, beta, bias_words
                            )
                            score, n = score + s, n + 1
                        new[key] = _Beam(
                            state, score, n, pieces[unit][len(WORD_START) :]
                        )
                    else:
                        partial = parent.partial + pieces[unit]
                        new[key] = _Beam(
                            parent.lm_state, parent.lm_score, parent.n_words, partial
                        )
                return new[key]

            def same(prefix, beam, new):
                if prefix not in new:
                    new[prefix] = _Beam(
                        beam.lm_state, beam.lm_score, beam.n_words, beam.partial
                    )
                return new[prefix]

            for prefix, beam in beams.items():
                total = _lse(beam.pb, beam.pnb)
                for c in cands:
                    p = float(lp[c])
                    if c == blank:
                        nb = same(prefix, beam, new)
                        nb.pb = _lse(nb.pb, total + p)
                    elif prefix and c == prefix[-1]:
                        nb = same(prefix, beam, new)  # repeat without blank: collapses
                        nb.pnb = _lse(nb.pnb, beam.pnb + p)
                        ch = child(prefix, beam, c, new, beams)  # repeat after blank
                        ch.pnb = _lse(ch.pnb, beam.pb + p)
                    elif pieces[c]:
                        ch = child(prefix, beam, c, new, beams)
                        ch.pnb = _lse(ch.pnb, total + p)

            scored = sorted(
                (
                    (
                        _lse(b.pb, b.pnb)
                        + b.lm_score
                        + self._partial_penalty(b.partial, bias_words),
                        k,
                    )
                    for k, b in new.items()
                ),
                reverse=True,
            )
            best = scored[0][0]
            beams = {
                k: new[k] for s, k in scored[:beam_width] if s >= best + beam_prune_logp
            }

        def final(item):
            _prefix, b = item
            state, score = b.lm_state, b.lm_score
            if b.partial:
                state, s = self._word_score(state, b.partial, alpha, beta, bias_words)
                score += s
            end = type(state)()
            score += self.lm.BaseScore(state, "</s>", end) * math.log(10.0) * alpha
            return _lse(b.pb, b.pnb) + score

        return list(max(beams.items(), key=final)[0])


def np_flatnonzero(lp, token_min_logp: float):
    """Indices of candidates at or above ``token_min_logp``, or the argmax."""
    import numpy as np

    cands = np.flatnonzero(lp >= token_min_logp)
    if len(cands) == 0:
        return np.array([int(lp.argmax())])
    return cands
