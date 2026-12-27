"""Load benchmark: concurrent live streams plus mixed bulk, reporting the P2 bars.

Drives the real engine directly (no HTTP server needed): ``--streams`` live
streams feed 480 ms frames at real-time pace while ``--bulk`` files of 30-120 s
decode in the background. Reads the engine's own counters and reports the P2
observability suite: TTFT p50/p95, RTFx, queue-wait p95, shed count, step-latency
p95, and resident set size.

Pass bars (spec §4.6): the live streams hold p95 step <= 40 ms with zero sheds,
and the mixed load holds RTFx >= 50. Exit status is 0 only when every bar that
ran passes.

Usage:
    .venv/bin/python scripts/benchmark.py --streams 64 --bulk 10 --seconds 30
    .venv/bin/python scripts/benchmark.py --streams 1 --bulk 0 --seconds 5
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from app.audio import SAMPLE_RATE
from app.config import Settings
from app.engine import TranscriptionEngine

STEP_SECONDS = 0.48
STEP_SAMPLES = int(STEP_SECONDS * SAMPLE_RATE)


def rss_mb() -> float:
    """Resident set size in MiB, from /proc on Linux or getrusage elsewhere."""
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    import resource

    # macOS reports bytes; Linux getrusage reports kilobytes.
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage / (1024.0 * 1024.0) if sys.platform == "darwin" else usage / 1024.0


def tone(seconds: float, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
    return (0.25 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def run_stream(
    engine: TranscriptionEngine,
    seconds: float,
    step_times: list[float],
    lock: threading.Lock,
    stop: threading.Event,
) -> None:
    """One live stream: feed frames at real-time pace, timing each step."""
    live = engine.new_live_session()
    frame = tone(STEP_SECONDS)
    deadline = time.monotonic() + seconds
    try:
        while not stop.is_set() and time.monotonic() < deadline:
            started = time.monotonic()
            live.accept(frame)
            elapsed_ms = (time.monotonic() - started) * 1000.0
            with lock:
                step_times.append(elapsed_ms)
            # Real-time pace: sleep the remainder of the step window.
            remainder = STEP_SECONDS - (time.monotonic() - started)
            if remainder > 0:
                time.sleep(remainder)
    finally:
        live.close()


def run_bulk(
    engine: TranscriptionEngine,
    index: int,
    seconds: float,
    stop: threading.Event,
) -> None:
    """One bulk file: decode a 30-120 s piece and wait for the result."""
    length = 30.0 + (index % 4) * 30.0  # 30, 60, 90, 120 s
    wav = tone(min(length, seconds + 30.0))
    with contextlib.suppress(Exception):
        engine.transcribe(wav)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(q * len(ordered)))
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--streams", type=int, default=64)
    parser.add_argument("--bulk", type=int, default=10)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--step-ms", type=float, default=40.0)
    parser.add_argument("--rtfx", type=float, default=50.0)
    args = parser.parse_args()

    settings = Settings.from_env()
    if args.device:
        settings = replace_device(settings, args.device)
    engine = TranscriptionEngine(settings)
    engine.load()

    step_times: list[float] = []
    lock = threading.Lock()
    stop = threading.Event()
    threads: list[threading.Thread] = []

    rss_before = rss_mb()
    started = time.monotonic()

    for _ in range(args.streams):
        thread = threading.Thread(
            target=run_stream,
            args=(engine, args.seconds, step_times, lock, stop),
            daemon=True,
        )
        thread.start()
        threads.append(thread)
    for index in range(args.bulk):
        thread = threading.Thread(
            target=run_bulk, args=(engine, index, args.seconds, stop), daemon=True
        )
        thread.start()
        threads.append(thread)

    for thread in threads:
        thread.join(timeout=args.seconds + 60.0)
    stop.set()

    wall = time.monotonic() - started
    core = engine.metrics().get("core") or {}
    step_p95 = percentile(step_times, 0.95)
    rtfx = core.get("rtfx")
    shed = core.get("shed", 0)
    ttft_p50 = core.get("ttft_p50_ms")
    ttft_p95 = core.get("ttft_p95_ms")
    queue_p95 = core.get("queue_wait_p95_ms")
    rss_after = rss_mb()

    print(f"streams={args.streams} bulk={args.bulk} wall={wall:.1f}s")
    print(
        f"step_p95_ms={_fmt(step_p95)}  ttft_p50_ms={_fmt(ttft_p50)}  ttft_p95_ms={_fmt(ttft_p95)}"
    )
    print(f"queue_wait_p95_ms={_fmt(queue_p95)}  rtfx={_fmt(rtfx)}  shed={shed}")
    print(
        f"rss_mb before={rss_before:.1f} after={rss_after:.1f} delta={rss_after - rss_before:+.1f}"
    )

    checks: list[bool] = []
    if args.streams > 0:
        checks.append(step_p95 is not None and step_p95 <= args.step_ms)
        checks.append(shed == 0)
    if args.bulk > 0:
        checks.append(rtfx is not None and rtfx >= args.rtfx)

    passed = sum(1 for c in checks if c)
    for check, label in zip(
        checks,
        [f"step p95 <= {args.step_ms} ms", "zero sheds", f"RTFx >= {args.rtfx}"],
        strict=False,
    ):
        print(f"{'PASS' if check else 'FAIL'} {label}")
    print(f"\n{passed}/{len(checks)} benchmark bars passed")
    return 0 if passed == len(checks) else 1


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def replace_device(settings: Settings, device: str) -> Settings:
    from dataclasses import replace

    return replace(settings, device=device)


if __name__ == "__main__":
    sys.exit(main())
