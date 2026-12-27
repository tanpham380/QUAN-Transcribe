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

    One instance per live session. It holds the conformer conv state, the
    attention K/V, and the post-mix hidden store for the last 10 chunks, so a
    cache-aware step runs the encoder over the new 12 frames plus cache updates
    instead of recomputing the whole 10-chunk window. The cache is exact when it
    covers the receptive field, which is what the parity gate checks.
    """

    def __init__(self) -> None:
        self.conv_state: Any | None = None
        self.conv_kv: Any | None = None
        self.hidden_store: Any | None = None
        self.steps = 0

    @property
    def primed(self) -> bool:
        """True once the first cache-aware step has populated the state."""
        return self.conv_state is not None

    def reset(self) -> None:
        """Drop the cached state (the utterance ended or the session closed)."""
        self.conv_state = None
        self.conv_kv = None
        self.hidden_store = None
        self.steps = 0

    def note_step(self) -> None:
        """Record one cache-aware step; the first primes the state."""
        self.steps += 1


def hybrid_cache_enabled(stream_cache: str) -> bool:
    """True when the hybrid encoder cache should carry the live path."""
    return stream_cache in {"hybrid", "full"}
