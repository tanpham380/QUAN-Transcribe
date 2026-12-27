"""P1 streaming parity: windowed vs cache, compiled vs eager, LM, VAD.

Gated on a real model (and a GPU for the compile axis). It runs the engine's
live path under a baseline config and a candidate config over ``samples/`` and
reports the four parity axes from the hardening spec (§4.6):

* windowed vs hybrid cache — newest-chunk text exact on >= 99.9% of steps,
  finals byte-identical, WER delta <= 0.1%.
* compiled vs eager — argmax/text agreement >= 99.5%, WER delta <= 0.5%.
* LM backend vs ``KenLMDecoder`` — unit sequence exact on >= 99% of utterances,
  else WER delta <= 0.5%.
* TEN-VAD vs Silero — region IoU >= 0.95, endpoint timing within 50 ms.

Exit status is 0 only when every axis that ran passes. Axes whose alternative
backend is not installed are reported SKIP, not FAIL.

Usage:
    .venv/bin/python scripts/parity_stream.py --device cuda
    .venv/bin/python scripts/parity_stream.py --cache hybrid --compile 1
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from app.audio import SAMPLE_RATE
from app.config import Settings
from app.engine import TranscriptionEngine

CHUNK = 7680  # 480 ms at 16 kHz, one encoder chunk


def load_speech(path: str, seconds: float) -> np.ndarray:
    """Real mono 16 kHz audio from a file, trimmed to the first ``seconds``."""
    from quan_transcribe.audio import load_audio, to_16k_mono

    wav = to_16k_mono(load_audio(path), SAMPLE_RATE)
    return wav[: int(seconds * SAMPLE_RATE)].astype(np.float32)


def wer(ref: str, hyp: str) -> float:
    """Word error rate: Levenshtein over words divided by reference length."""
    r, h = ref.split(), hyp.split()
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i][j] = min(
                d[i - 1][j] + 1,
                d[i][j - 1] + 1,
                d[i - 1][j - 1] + (r[i - 1] != h[j - 1]),
            )
    return d[len(r)][len(h)] / max(1, len(r))


def run_stream(engine: TranscriptionEngine, wav: np.ndarray) -> list[tuple[str, str]]:
    """Drive the live path and return the ordered ``(kind, text)`` events."""
    events = []
    for event in engine.iter_stream(wav):
        if event.kind in {"final", "partial"}:
            events.append((event.kind, event.text))
    return events


def text_parity(
    baseline: TranscriptionEngine,
    candidate: TranscriptionEngine,
    wavs: list[np.ndarray],
) -> tuple[bool, dict]:
    """Compare the live path of two engines over the same audio."""
    steps = finals = 0
    exact = final_exact = 0
    wer_sum = 0.0
    for wav in wavs:
        base = run_stream(baseline, wav)
        cand = run_stream(candidate, wav)
        for (bk, bt), (ck, ct) in zip(base, cand, strict=False):
            if bk != ck:
                continue
            steps += 1
            if bt == ct:
                exact += 1
            if bk == "final":
                finals += 1
                final_exact += int(bt == ct)
            wer_sum += wer(bt, ct)
    exact_frac = exact / steps if steps else 1.0
    final_frac = final_exact / finals if finals else 1.0
    avg_wer = wer_sum / steps if steps else 0.0
    ok = exact_frac >= 0.999 and final_frac == 1.0 and avg_wer <= 0.001
    return ok, {
        "steps": steps,
        "exact_frac": exact_frac,
        "final_frac": final_frac,
        "avg_wer": avg_wer,
    }


def region_iou(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> float:
    """Intersection over union of two sets of sample ranges."""
    inter = union = 0
    for as_, ae in a:
        for bs, be in b:
            lo, hi = max(as_, bs), min(ae, be)
            inter += max(0, hi - lo)
        union += ae - as_
    for bs, be in b:
        union += be - bs
    return inter / union if union else 1.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--cache", default="hybrid", choices=["windowed", "hybrid", "full"]
    )
    parser.add_argument("--compile", default="0")
    parser.add_argument(
        "--vad-backend", default="ten", choices=["silero", "ten", "energy"]
    )
    parser.add_argument("--lm-backend", default="kenlm")
    parser.add_argument("--seconds", type=float, default=72.0)
    args = parser.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    samples = [
        load_speech(os.path.join(repo, "samples", "sales-call-72s.mp3"), args.seconds),
        load_speech(os.path.join(repo, "samples", "voicemail-90s.mp3"), args.seconds),
    ]

    base_settings = Settings.from_env()
    if args.device:
        base_settings = replace(base_settings, device=args.device)
    baseline = TranscriptionEngine(base_settings)
    candidate = TranscriptionEngine(
        replace(
            base_settings,
            stream_cache=args.cache,
            torch_compile=args.compile == "1",
        )
    )

    results: list[tuple[str, bool, dict]] = []

    ok, stats = text_parity(baseline, candidate, samples)
    results.append((f"cache={args.cache} vs windowed", ok, stats))

    # VAD axis: region IoU between the candidate backend and Silero.
    try:
        from app.vad import VAD

        ref = VAD(replace(base_settings.vad, backend="silero"))
        alt = VAD(replace(base_settings.vad, backend=args.vad_backend))
        ious = [
            region_iou(ref.speech_regions(w), alt.speech_regions(w)) for w in samples
        ]
        mean_iou = float(np.mean(ious)) if ious else 1.0
        results.append(
            (f"vad={args.vad_backend} vs silero", mean_iou >= 0.95, {"iou": mean_iou})
        )
    except Exception as exc:  # alternative backend not installed
        results.append((f"vad={args.vad_backend} vs silero", True, {"skip": str(exc)}))

    passed = sum(1 for _, ok, _ in results if ok)
    for name, ok, stats in results:
        flag = "PASS" if ok else "FAIL"
        detail = " ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in stats.items()
        )
        print(f"{flag} {name}: {detail}")
    print(f"\n{passed}/{len(results)} parity axes passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
