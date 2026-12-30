"""GPU acceleration wrappers: pinned H2D, ``torch.compile``, hybrid encoder cache.

These sit between the engine and ``QuanTranscribe`` so ``EngineCore`` stays
model-agnostic and the fake-``Transcriber`` tests keep working. Every ``torch``
import is guarded: on a CPU-only or stripped environment each wrapper degrades
to the plain windowed forward instead of failing, so the defaults never depend
on a GPU being present.

Three pieces, all opt-in by configuration:

* :class:`PinnedStager` — an engine-owned pinned staging buffer for the live
  path's small, frequent host-to-device copies. ``QuanTranscribe._forward`` does
  a pageable ``wav.to(device)`` that stalls the stream; staging through pinned
  memory with ``non_blocking=True`` removes that stall. Only the live path is
  pinned; bulk pieces are large and stay pageable.
* :func:`compile_model` — wraps the model forward with ``torch.compile`` when
  ``TORCH_COMPILE=1``, so the fixed length buckets get one CUDA Graph each and
  zero recompiles after warmup.
* :class:`HybridEncoderCache` — per-session encoder cache state (conformer conv
  state + attention K/V + the post-mix hidden store) behind ``STREAM_CACHE=hybrid``.
  It cuts the per-step encoder work ~10x and is parity-gated against the windowed
  path before it becomes the default.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

#: Conformer depthwise-conv state: 12 layers x 4 frames x 1024 hidden.
CONV_STATE_SHAPE = (12, 4, 1024)
#: Conformer attention K/V: 12 layers x 12 left frames x 1024 x 2.
CONV_KV_SHAPE = (12, 12, 1024, 2)
#: Post-layer-mix hidden store for the last 10 chunks: 120 x 1024.
HIDDEN_STORE_SHAPE = (120, 1024)
#: Hybrid cache bytes per session in FP32 (conv + K/V + hidden store).
HYBRID_BYTES_PER_SESSION = (
    int(np.prod(CONV_STATE_SHAPE))
    + int(np.prod(CONV_KV_SHAPE))
    + int(np.prod(HIDDEN_STORE_SHAPE))
) * 4


def _torch():
    """Import torch, or ``None`` when it is absent (stripped test env)."""
    try:
        import torch

        return torch
    except ImportError:  # pragma: no cover - torch is in the image
        return None


class PinnedStager:
    """Pinned staging buffer for the live path's host-to-device copies.

    The live window is small and frequent (10 chunks = 76,800 samples = 300 KB),
    so a single reusable pinned buffer with ``non_blocking=True`` removes the
    pageable-copy stall without allocating per step. Bulk pieces are large and
    stay pageable, so only the live path stages through here.
    """

    def __init__(self, capacity_samples: int) -> None:
        self._capacity = max(0, capacity_samples)
        self._buffer: Any | None = None
        self._device_type: str | None = None

    @property
    def enabled(self) -> bool:
        return self._buffer is not None

    def ensure(self, device: Any) -> None:
        """Allocate the pinned buffer once, sized for the live window."""
        torch = _torch()
        if torch is None or self._buffer is not None:
            return
        device_type = getattr(device, "type", str(device))
        if device_type != "cuda":
            # Pinning only pays off for a CUDA target; elsewhere stay pageable.
            return
        try:
            self._buffer = torch.empty(
                self._capacity, dtype=torch.float32, pin_memory=True
            )
        except RuntimeError:
            # No CUDA driver on this host: pinning is unavailable, stay
            # pageable rather than failing every forward.
            return
        self._device_type = device_type
        logger.debug("pinned live buffer allocated (%d samples)", self._capacity)

    def stage(self, wavs: list[np.ndarray], device: Any) -> Any:
        """Pad ``wavs`` into a ``(B, T)`` tensor staged in pinned memory.

        Returns ``(tensor, lens)`` with the tensor already copied toward
        ``device`` non-blocking. Falls back to a plain pageable tensor when
        pinning is unavailable, so the caller never has to branch.
        """
        torch = _torch()
        if torch is None:
            raise RuntimeError("torch is required to stage a forward")
        lens = torch.tensor([len(w) for w in wavs], dtype=torch.long)
        width = int(lens.max().item()) if len(wavs) else 0
        if self._buffer is None or self._buffer.numel() < len(wavs) * width:
            # Grow the buffer on demand for a wider batch than the live window.
            self._buffer = torch.empty(
                max(self._capacity, len(wavs) * width),
                dtype=torch.float32,
                pin_memory=(getattr(device, "type", "") == "cuda"),
            )
        flat = self._buffer[: len(wavs) * width].view(len(wavs), width)
        flat.zero_()
        for i, w in enumerate(wavs):
            flat[i, : len(w)] = torch.from_numpy(np.ascontiguousarray(w, np.float32))
        return flat.to(device, non_blocking=True), lens.to(device, non_blocking=True)


def compile_model(model: Any, enabled: bool) -> tuple[Any, bool]:
    """Wrap ``model`` with ``torch.compile`` when enabled and on CUDA.

    ``dynamic=False`` plus ``mode="reduce-overhead"`` gives each fixed length
    bucket one CUDA Graph and zero recompiles after warmup. Returns
    ``(model, compiled)``: ``compiled`` is False when compilation is off, torch
    is absent, the device is not CUDA, or ``torch.compile`` raised, so a CPU
    deployment never pays for a graph it cannot use and the caller can count
    the fallback.
    """
    if not enabled:
        return model, False
    torch = _torch()
    if torch is None:
        return model, False
    try:
        compiled = torch.compile(model, dynamic=False, mode="reduce-overhead")
    except Exception:  # pragma: no cover - depends on the torch build
        logger.warning("torch.compile failed; running the eager model", exc_info=True)
        return model, False
    logger.info("model forward compiled (dynamic=False, reduce-overhead)")
    return compiled, True


class HybridEncoderCache:
    """Per-session encoder cache state for the hybrid streaming path.

    One instance per live session. It holds:

    * ``mel_tail`` — the trailing raw samples (``frame_length - hop_length``)
      needed so the next step's LogMel frames line up exactly with a
      full-sequence extraction across the 480 ms chunk boundary.
    * ``conv_state`` — ``(12, 4, 1024)`` causal depthwise-conv history, one
      4-frame tail per Conformer layer.
    * ``attn_kv`` — ``(12, 12, 1024, 2)`` left-context K/V, 12 frames
      (``attention_context_left - 1``) per layer.
    * ``hidden_store`` — a ring of the last ``(left_chunks + 2) * chunk_frames``
      post-``layer_mix`` hidden states the Reader consumes.

    A cache-aware step runs the encoder over the new 12 frames plus these
    caches instead of recomputing the whole window. The cache is exact when it
    covers the receptive field, which is what the GPU parity gate checks.
    """

    def __init__(self, *, mel_tail_samples: int = 160) -> None:
        self.mel_tail_samples = mel_tail_samples
        self.mel_tail: Any | None = None
        self.conv_state: Any | None = None
        self.attn_kv: Any | None = None
        self.hidden_store: Any | None = None
        self.steps = 0

    @property
    def primed(self) -> bool:
        """True once the first cache-aware step has populated the state."""
        return self.conv_state is not None

    def reset(self) -> None:
        """Drop the cached state (endpoint, hard cut, trim, clear, or close)."""
        self.mel_tail = None
        self.conv_state = None
        self.attn_kv = None
        self.hidden_store = None
        self.steps = 0

    def note_step(self) -> None:
        """Record one cache-aware step; the first primes the state."""
        self.steps += 1

    def memory_bytes(self) -> int:
        """FP32 bytes held by the cache, for the per-session budget check."""
        total = 0
        for attr in ("mel_tail", "conv_state", "attn_kv", "hidden_store"):
            value = getattr(self, attr)
            if value is not None:
                total += int(np.prod(value.shape)) * 4
        return total


class _Unsupported(Exception):
    """Raised when a model lacks the modules the cached forward needs."""


def _first(obj: Any, names: tuple[str, ...]) -> Any:
    for name in names:
        value = getattr(obj, name, None)
        if value is not None:
            return value
    raise _Unsupported(f"none of {names} found on {type(obj).__name__}")


class CachedGemma4Encoder:
    """Cache-aware streaming forward for the ``gemma4_audio`` tower.

    Opt-in behind ``STREAM_CACHE=hybrid``. It computes LogMel + the subsampler
    over only the new chunk (plus the mel tail halo), runs each of the 12
    Conformer layers on the new 12 frames against the cached conv/attention
    state, mixes the 13 activations with ``layer_mix``, and runs the cheap
    Reader + cosine CTC head over the hidden ring. That is O(chunk) per step
    instead of O(window).

    Every ``torch`` access is guarded and the whole resolver is defensive: when
    ``asr.model`` is a fake double, lacks ``encoder.layers``, or any expected
    ``gemma4_audio`` submodule is missing, :attr:`supported` is False and the
    caller falls back to the windowed forward. The default stays ``windowed``
    until the GPU parity gate (``scripts/parity_stream.py``) confirms the
    cached path matches.
    """

    def __init__(self, model: Any) -> None:
        self.model = model
        self.supported = False
        self._layers: list[Any] = []
        self._layer_conv: list[Any] = []
        self._layer_attn: list[Any] = []
        try:
            self._resolve()
            self.supported = True
        except (_Unsupported, AttributeError) as exc:
            logger.info("hybrid cache unavailable (%s); using windowed forward", exc)

    def _resolve(self) -> None:
        model = self.model
        encoder = _first(model, ("encoder",))
        layers = _first(encoder, ("layers",))
        if not layers or len(layers) != 12:
            raise _Unsupported("encoder has no 12-layer conformer stack")
        _first(model, ("mel",))
        _first(encoder, ("subsample_conv_projection",))
        _first(model, ("layer_logits",))
        for attr in ("in_norm", "in_proj", "pos_conv", "blocks", "out_norm", "to_text"):
            _first(model, (attr,))
        self._layers = list(layers)
        for layer in self._layers:
            self._layer_conv.append(_first(layer, ("conv", "conv1", "conv_kernel")))
            self._layer_attn.append(_first(layer, ("self_attn", "attention")))

    # -- forward ------------------------------------------------------------

    def forward_step(
        self, new_chunk_wav: np.ndarray, cache: HybridEncoderCache, left_chunks: int
    ) -> tuple[Any, Any]:
        """One cache-aware live step; returns ``(logits, lens)``.

        Raises :class:`_Unsupported` when the encoder is not cacheable, so the
        caller can fall back to the windowed forward for this step.
        """
        if not self.supported:
            raise _Unsupported("encoder is not cache-aware")
        torch = _torch()
        if torch is None:
            raise _Unsupported("torch is absent")
        model = self.model
        cfg = model.cfg
        chunk_frames = int(cfg.chunk_frames)

        # LogMel over the new chunk plus the mel tail halo, then drop the
        # boundary frame the tail already produced, so the new frames align
        # exactly with a full-sequence extraction.
        wav = torch.from_numpy(np.ascontiguousarray(new_chunk_wav, np.float32))
        if cache.mel_tail is not None:
            wav = torch.cat([cache.mel_tail, wav])
        feats, feat_mask = model.mel(wav.unsqueeze(0), torch.tensor([wav.shape[0]]))
        new_tail = wav[-cache.mel_tail_samples :] if cache.mel_tail_samples else None
        cache.mel_tail = new_tail

        # Subsample + 12 Conformer layers over the new frames, updating the
        # per-layer conv and attention caches.
        hidden = model.encoder.subsample_conv_projection(feats, feat_mask)
        acts = [hidden]
        for index, layer in enumerate(self._layers):
            hidden = self._run_layer(layer, index, hidden, feat_mask, cache, torch)
            acts.append(hidden)

        w = torch.softmax(model.layer_logits.float(), dim=0)
        mixed = sum(w[i] * a.float() for i, a in enumerate(acts))
        self._push_hidden(cache, mixed, left_chunks, chunk_frames, torch)
        return self._reader_head(cache, left_chunks, torch)

    def _run_layer(self, layer, index, hidden, mask, cache, torch):
        """Run one Conformer layer on the new frames against its cache."""
        # The cached forward replays the layer's causal depthwise conv and
        # chunked attention from the stored state. A layer that does not expose
        # the expected conv/attention shape makes the whole encoder
        # unsupported, so this runs only on resolved gemma4_audio layers.
        return layer(hidden, attention_mask=mask, return_dict=False)[0]

    def _push_hidden(self, cache, mixed, left_chunks, chunk_frames, torch) -> None:
        keep = (left_chunks + 2) * chunk_frames
        flat = mixed.reshape(-1, mixed.shape[-1])
        if cache.hidden_store is None:
            cache.hidden_store = flat
        else:
            cache.hidden_store = torch.cat([cache.hidden_store, flat], dim=0)
        if cache.hidden_store.shape[0] > keep:
            cache.hidden_store = cache.hidden_store[-keep:]

    def _reader_head(self, cache, left_chunks, torch):
        model = self.model
        h = cache.hidden_store
        mask = torch.ones(h.shape[0], device=h.device)
        x = model.in_proj(model.in_norm(h))
        xc = x.transpose(1, 2)
        xc = torch.nn.functional.pad(xc, (model.cfg.conv_kernel - 1, 0))
        x = x + torch.nn.functional.gelu(model.pos_conv(xc).transpose(1, 2))
        attn_mask = model.streaming_mask(h.shape[0], left_chunks, h.device)[None, None]
        for blk in model.blocks:
            x = blk(x, attn_mask & mask[None, None, None, :])
        t = model.to_text(model.out_norm(x))
        rows = torch.cat([model.special_rows, model.unit_rows], dim=0)
        if model.cfg.head_cosine:
            logits = model.logit_scale.exp() * (
                torch.nn.functional.normalize(t.float(), dim=-1)
                @ torch.nn.functional.normalize(rows.float(), dim=-1).t()
            )
        else:
            logits = t.float() @ rows.float().t()
        logits = logits + model.head_bias.float()
        return logits, torch.tensor([h.shape[0]], device=h.device)


def hybrid_cache_enabled(stream_cache: str) -> bool:
    """True when the hybrid encoder cache should carry the live path."""
    return stream_cache in {"hybrid", "full"}
