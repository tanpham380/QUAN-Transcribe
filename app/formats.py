"""Rendering of transcription results into OpenAI's response formats.

The text is always the model's native output: no punctuation, capitalization,
ITN or phoneme stage is added here. Speaker diarization is metadata only — it
rides along as a separate ``speaker`` field, and only ``srt``/``vtt`` render it
as a ``[SPEAKER_xx] `` line prefix when diarization is on.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from typing import Any

from .audio import Segment, merge_segments_by_sentence  # re-exported for callers

__all__ = [
    "MEDIA_TYPES",
    "merge_segments_by_sentence",
    "render",
    "to_srt",
    "to_verbose_json",
    "to_vtt",
    "transcript_text",
]


def _timestamp(seconds: float, *, comma: bool) -> str:
    if seconds < 0:
        seconds = 0.0
    millis = round(seconds * 1000)
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    sep = "," if comma else "."
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{millis:03d}"


def _subtitle_text(segment: Segment, diarize: bool) -> str:
    """The subtitle line: raw text, prefixed with the speaker when diarized."""
    if diarize and segment.speaker:
        return f"[{segment.speaker}] {segment.text}"
    return segment.text


def to_srt(segments: Sequence[Segment], *, diarize: bool = False) -> str:
    blocks = []
    for index, segment in enumerate(segments, start=1):
        blocks.append(
            "\n".join(
                [
                    str(index),
                    (
                        f"{_timestamp(segment.start, comma=True)} --> "
                        f"{_timestamp(segment.end, comma=True)}"
                    ),
                    _subtitle_text(segment, diarize),
                ]
            )
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def to_vtt(segments: Sequence[Segment], *, diarize: bool = False) -> str:
    lines = ["WEBVTT", ""]
    for segment in segments:
        lines.append(
            f"{_timestamp(segment.start, comma=False)} --> "
            f"{_timestamp(segment.end, comma=False)}"
        )
        lines.append(_subtitle_text(segment, diarize))
        lines.append("")
    return "\n".join(lines)


def transcript_text(segments: Iterable[Segment]) -> str:
    return " ".join(s.text for s in segments if s.text).strip()


def to_verbose_json(
    segments: Sequence[Segment],
    *,
    language: str,
    duration: float,
    model: str,
    task: str = "transcribe",
) -> dict[str, Any]:
    seg_list: list[dict[str, Any]] = []
    words: list[dict[str, Any]] = []
    for index, segment in enumerate(segments):
        item: dict[str, Any] = {
            "id": index,
            "seek": 0,
            "start": round(segment.start, 3),
            "end": round(segment.end, 3),
            "text": f" {segment.text}" if segment.text else "",
            "tokens": [],
            "temperature": 0.0,
            "avg_logprob": (
                round(segment.avg_logprob, 4)
                if segment.avg_logprob is not None
                else 0.0
            ),
            "compression_ratio": 1.0,
            "no_speech_prob": (
                round(segment.no_speech_prob, 4)
                if segment.no_speech_prob is not None
                else 0.0
            ),
        }
        if segment.speaker:
            item["speaker"] = segment.speaker
        for word in segment.words:
            words.append(
                {
                    "word": word.text,
                    "start": round(word.start, 3),
                    "end": round(word.end, 3),
                }
            )
        seg_list.append(item)

    payload: dict[str, Any] = {
        "task": task,
        "language": language,
        "duration": round(duration, 3),
        "text": transcript_text(segments),
        "segments": seg_list,
        "words": words,
        "model": model,
    }
    return payload


def render(
    response_format: str,
    segments: Sequence[Segment],
    *,
    language: str,
    duration: float,
    model: str,
    task: str = "transcribe",
    diarize: bool = False,
) -> str:
    """Render ``segments`` in the requested OpenAI ``response_format``."""
    fmt = (response_format or "json").lower()
    if fmt == "text":
        return transcript_text(segments)
    if fmt == "srt":
        return to_srt(segments, diarize=diarize)
    if fmt == "vtt":
        return to_vtt(segments, diarize=diarize)
    if fmt == "verbose_json":
        return json.dumps(
            to_verbose_json(
                segments,
                language=language,
                duration=duration,
                model=model,
                task=task,
            ),
            ensure_ascii=False,
        )
    if fmt == "json":
        data: dict[str, Any] = {"text": transcript_text(segments)}
        return json.dumps(data, ensure_ascii=False)
    raise ValueError(f"unsupported response_format: {response_format!r}")


MEDIA_TYPES = {
    "json": "application/json",
    "verbose_json": "application/json",
    "text": "text/plain; charset=utf-8",
    "srt": "application/x-subrip; charset=utf-8",
    "vtt": "text/vtt; charset=utf-8",
}
