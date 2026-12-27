"""Optional speaker diarization: labels segments, never edits text.

Diarization is metadata. It fills ``Segment.speaker`` and nothing else: the
transcript characters, the cut points and the timestamps are untouched, and
only ``srt``/``vtt`` render the label (as a ``[SPEAKER_xx] `` prefix) when
diarization is on. The default backend is a no-op, so a deployment that leaves
diarization off pays nothing.

The ONNX backend extracts one speaker embedding per segment with a lightweight
graph (input ``wav``, output ``embedding``) and clusters the embeddings by
cosine similarity: a segment joins the closest cluster when the similarity is
above the threshold, otherwise it opens a new cluster, up to ``max_speakers``.
A missing model, a missing onnxruntime, or any load failure disables diarization
with a warning instead of failing the request.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Protocol, runtime_checkable

import numpy as np

from .audio import Segment

logger = logging.getLogger(__name__)

#: Cosine similarity above which two embeddings are the same speaker.
CLUSTER_THRESHOLD = 0.5
#: Speaker id format, matching the subtitle prefix ``[SPEAKER_xx] ``.
LABEL_FORMAT = "SPEAKER_%02d"


def label(index: int) -> str:
    """Format a speaker index as ``SPEAKER_XX``."""
    return LABEL_FORMAT % index


@runtime_checkable
class Diarizer(Protocol):
    """Assigns speaker labels to decoded segments."""

    def assign(self, wav: np.ndarray, segments: list[Segment]) -> list[Segment]:
        """Return ``segments`` with ``speaker`` filled. Never edits text."""
        ...

    def identify(self, wav: np.ndarray) -> str:
        """Return the speaker id of a single utterance ("" when unknown)."""
        ...


class NoopDiarizer:
    """The disabled diarizer: returns the segments unchanged."""

    def assign(self, wav: np.ndarray, segments: list[Segment]) -> list[Segment]:
        return segments

    def identify(self, wav: np.ndarray) -> str:
        return ""


class OnnxDiarizer:
    """Speaker embeddings from an ONNX graph, clustered by cosine similarity."""

    def __init__(
        self,
        model_path: str,
        *,
        max_speakers: int = 8,
        threshold: float = CLUSTER_THRESHOLD,
    ) -> None:
        self.model_path = model_path
        self.max_speakers = max(1, max_speakers)
        self.threshold = threshold
        self._session = None
        self._load_lock = threading.Lock()
        self._run_lock = threading.Lock()
        self.disabled = False

    def _load(self):
        if self._session is not None:
            return self._session
        with self._load_lock:
            if self._session is None:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.log_severity_level = 3
                self._session = ort.InferenceSession(
                    self.model_path, opts, providers=["CPUExecutionProvider"]
                )
        return self._session

    def _embedding(self, wav: np.ndarray) -> np.ndarray:
        session = self._load()
        samples = np.ascontiguousarray(wav, dtype=np.float32).reshape(1, -1)
        with self._run_lock:
            outputs = session.run(None, {"wav": samples})
        embedding = np.asarray(outputs[0], dtype=np.float64).reshape(-1)
        norm = float(np.linalg.norm(embedding))
        if norm <= 0:
            raise ValueError("empty speaker embedding")
        return embedding / norm

    def assign(self, wav: np.ndarray, segments: list[Segment]) -> list[Segment]:
        if not segments:
            return segments
        centroids: list[np.ndarray] = []
        labels: list[str] = []
        for segment in segments:
            start = max(0, int(segment.start * 16000))
            end = min(len(wav), int(segment.end * 16000))
            piece = wav[start:end] if end > start else np.zeros(1600, dtype=np.float32)
            try:
                embedding = self._embedding(piece)
            except Exception:
                logger.warning(
                    "diarization failed on a segment; keeping it unlabelled",
                    exc_info=True,
                )
                segment.speaker = None
                continue
            best, best_sim = -1, -1.0
            for index, centroid in enumerate(centroids):
                similarity = float(embedding @ centroid)
                if similarity > best_sim:
                    best, best_sim = index, similarity
            if best >= 0 and best_sim >= self.threshold:
                segment.speaker = labels[best]
                continue
            if len(centroids) >= self.max_speakers:
                # The cluster budget is spent: the closest cluster wins even
                # below the threshold, so the label stays stable.
                segment.speaker = labels[best] if best >= 0 else labels[0]
                continue
            centroids.append(embedding)
            labels.append(label(len(centroids) - 1))
            segment.speaker = labels[-1]
        return segments

    def identify(self, wav: np.ndarray) -> str:
        try:
            embedding = self._embedding(wav)
        except Exception:
            logger.warning("diarization identify failed", exc_info=True)
            return ""
        return label(0) if float(np.linalg.norm(embedding)) > 0 else ""


class SessionDiarizer:
    """Per-session speaker clustering for one live stream.

    ``OnnxDiarizer.identify`` returns ``SPEAKER_00`` for every utterance because
    it has no memory. This wrapper owns the centroid state a single live stream
    accumulates across its finals and applies the same cosine rule as
    :meth:`OnnxDiarizer.assign`: a final joins the closest cluster when the
    similarity is above the threshold, otherwise it opens a new cluster, up to
    ``max_speakers``. The shared backend only supplies embeddings, so the ONNX
    session stays shared while the clusters stay per stream.
    """

    def __init__(self, backend: OnnxDiarizer) -> None:
        self._backend = backend
        self._centroids: list[np.ndarray] = []
        self._labels: list[str] = []
        self._lock = threading.Lock()

    def identify(self, wav: np.ndarray) -> str:
        """Label one final utterance, growing this stream's clusters."""
        try:
            embedding = self._backend._embedding(wav)
        except Exception:
            logger.warning(
                "live diarization failed; leaving it unlabelled", exc_info=True
            )
            return ""
        with self._lock:
            best, best_sim = -1, -1.0
            for index, centroid in enumerate(self._centroids):
                similarity = float(embedding @ centroid)
                if similarity > best_sim:
                    best, best_sim = index, similarity
            if best >= 0 and best_sim >= self._backend.threshold:
                return self._labels[best]
            if len(self._centroids) >= self._backend.max_speakers:
                # The cluster budget is spent: the closest cluster wins even
                # below the threshold, so the label stays stable.
                return self._labels[best] if best >= 0 else self._labels[0]
            self._centroids.append(embedding)
            self._labels.append(label(len(self._centroids) - 1))
            return self._labels[-1]

    def reset(self) -> None:
        """Drop all clusters (the stream ended or restarted)."""
        with self._lock:
            self._centroids = []
            self._labels = []


def resolve_model_path(model_path: str | None) -> str | None:
    """Find the speaker-embedding graph: a file, or the .onnx inside a folder."""
    if not model_path:
        return None
    if os.path.isfile(model_path):
        return model_path
    if os.path.isdir(model_path):
        for name in sorted(os.listdir(model_path)):
            if name.endswith(".onnx"):
                return os.path.join(model_path, name)
    return None


def from_settings(settings) -> Diarizer:
    """Build the diarizer for ``settings``; the Noop when disabled or unusable."""
    if not settings.diarization_enabled:
        return NoopDiarizer()
    path = resolve_model_path(settings.diarization_model)
    if path is None:
        logger.warning(
            "diarization is enabled but no model was found at %r; disabling",
            settings.diarization_model,
        )
        return NoopDiarizer()
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        logger.warning(
            "diarization is enabled but onnxruntime is not installed; disabling"
        )
        return NoopDiarizer()
    return OnnxDiarizer(path, max_speakers=settings.diarization_max_speakers)
