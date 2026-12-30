"""Diagnose leading-word dropout on the real model.

Runs the offline and streaming paths over the three verification clips and
checks the four acceptance criteria from the leading-dropout fix:

* no leading drop — the first word of the utterance survives on both paths;
* no buffer wipe — the streaming final keeps the head of a long call;
* no LocalAgreement stuck — the partial advances and the final is not a single
  word repeated;
* no word repetition on flush — the flushed final has no adjacent duplicate.

Usage:
    docker run --rm -v "$PWD:/work" -w /work <image> \
        python scripts/diagnose_leading_drop.py --device cuda
    .venv/bin/python scripts/diagnose_leading_drop.py --device cpu

Exit status is 0 only when every clip passes every check.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from app.audio import SAMPLE_RATE
from app.config import Settings
from app.engine import TranscriptionEngine

CLIPS = [
    # (path relative to the repo, expected first word or None for a consistency
    # check only)
    ("samples/extra/ok_tight.wav", "ok"),
    ("samples/extra/ok_over_4s.wav", "ok"),
    ("samples/extra/call_10s.wav", None),
]


def load_speech(path: str) -> np.ndarray:
    """Real mono 16 kHz audio from a file."""
    from quan_transcribe.audio import load_audio, to_16k_mono

    return to_16k_mono(load_audio(path), SAMPLE_RATE).astype(np.float32)


def first_word(text: str) -> str:
    words = text.split()
    return words[0].lower() if words else ""


def has_adjacent_repeat(text: str) -> bool:
    words = [w.lower() for w in text.split()]
    return any(a == b for a, b in itertools.pairwise(words))


def diagnose_clip(
    engine: TranscriptionEngine, name: str, wav: np.ndarray, expected_first: str | None
) -> tuple[bool, list[str]]:
    """Run both paths over one clip and return (ok, report lines)."""
    lines: list[str] = []
    ok = True

    # Offline path.
    segments = engine.transcribe(wav)
    offline = " ".join(s.text for s in segments if s.text).strip()
    lines.append(f"  offline: {offline!r}")
    if not offline:
        lines.append("  FAIL offline text is empty")
        ok = False

    # Streaming path.
    partials: list[str] = []
    finals: list[str] = []
    for event in engine.iter_stream(wav):
        if event.kind == "partial" and event.text:
            partials.append(event.text)
        elif event.kind == "final" and event.text:
            finals.append(event.text)
    last_final = finals[-1] if finals else ""
    lines.append(f"  streaming: {len(partials)} partials, {len(finals)} finals")
    lines.append(f"  last final: {last_final!r}")

    if not last_final:
        lines.append("  FAIL streaming produced no final")
        ok = False
        return ok, lines

    # No leading drop: the first word survives on both paths.
    off_first = first_word(offline)
    fin_first = first_word(last_final)
    if off_first and off_first != fin_first:
        lines.append(
            f"  FAIL leading word mismatch: offline {off_first!r} vs final {fin_first!r}"
        )
        ok = False
    if expected_first is not None and expected_first not in offline.lower():
        lines.append(
            f"  FAIL expected leading word {expected_first!r} missing from {offline!r}"
        )
        ok = False

    # No buffer wipe: the final keeps the head of the utterance.
    if off_first and off_first not in last_final.lower():
        lines.append(f"  FAIL buffer wipe: head word {off_first!r} missing from final")
        ok = False

    # No LocalAgreement stuck: the partial advances and the final is not one
    # word repeated.
    if len(partials) >= 2 and len(set(partials)) < 2:
        lines.append("  FAIL LocalAgreement stuck: every partial is identical")
        ok = False
    if has_adjacent_repeat(last_final):
        lines.append("  FAIL word repetition on flush")
        ok = False

    return ok, lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None)
    parser.add_argument("--model-path", default=None)
    args = parser.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    settings = Settings.from_env()
    if args.device:
        settings = replace(settings, device=args.device)
    if args.model_path:
        settings = replace(settings, model_path=args.model_path)
    engine = TranscriptionEngine(settings)

    all_ok = True
    for rel, expected_first in CLIPS:
        path = os.path.join(repo, rel)
        print(f"{rel}:")
        if not os.path.isfile(path):
            print("  FAIL clip missing")
            all_ok = False
            continue
        wav = load_speech(path)
        ok, lines = diagnose_clip(engine, rel, wav, expected_first)
        print("\n".join(lines))
        print(f"  {'PASS' if ok else 'FAIL'}")
        all_ok = all_ok and ok

    print("ALL PASS" if all_ok else "FAILURES PRESENT")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
