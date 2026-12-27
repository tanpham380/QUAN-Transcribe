"""Soak test: long-run live streams plus mixed bulk, tracking RSS and open fds.

Runs ``--streams`` live streams and ``--bulk`` bulk files continuously for
``--hours`` hours, sampling resident set size and open file descriptors every
``--interval`` seconds. At the end it reports the RSS slope and total growth and
passes when RSS stays flat (growth under ``--max-growth-mb``), which is the P2
soak bar: no leak under sustained mixed load.

Usage:
    .venv/bin/python scripts/soak.py --hours 24 --streams 32
    .venv/bin/python scripts/soak.py --hours 0.1 --streams 4 --interval 5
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


def rss_mb() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage / (1024.0 * 1024.0) if sys.platform == "darwin" else usage / 1024.0


def open_fds() -> int | None:
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return None


def tone(seconds: float, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
    return (0.25 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def stream_loop(
    engine: TranscriptionEngine, stop: threading.Event, frame: np.ndarray
) -> None:
    live = engine.new_live_session()
    try:
        while not stop.is_set():
            live.accept(frame)
            time.sleep(STEP_SECONDS)
    finally:
        live.close()


def bulk_loop(engine: TranscriptionEngine, index: int, stop: threading.Event) -> None:
    wav = tone(60.0)
    while not stop.is_set():
        with contextlib.suppress(Exception):
            engine.transcribe(wav)
        time.sleep(2.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--streams", type=int, default=32)
    parser.add_argument("--bulk", type=int, default=4)
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-growth-mb", type=float, default=200.0)
    args = parser.parse_args()

    settings = Settings.from_env()
    if args.device:
        from dataclasses import replace

        settings = replace(settings, device=args.device)
    engine = TranscriptionEngine(settings)
    engine.load()

    stop = threading.Event()
    frame = tone(STEP_SECONDS)
    threads: list[threading.Thread] = []
    for _ in range(args.streams):
        thread = threading.Thread(
            target=stream_loop, args=(engine, stop, frame), daemon=True
        )
        thread.start()
        threads.append(thread)
    for index in range(args.bulk):
        thread = threading.Thread(
            target=bulk_loop, args=(engine, index, stop), daemon=True
        )
        thread.start()
        threads.append(thread)

    started = time.monotonic()
    deadline = started + args.hours * 3600.0
    samples: list[tuple[float, float, int | None]] = []  # (t, rss_mb, fds)
    rss0 = rss_mb()
    fd0 = open_fds()
    samples.append((0.0, rss0, fd0))
    print(f"soak start: streams={args.streams} bulk={args.bulk} hours={args.hours}")
    print(f"t=0s rss={rss0:.1f}MB fds={fd0}")

    while time.monotonic() < deadline:
        time.sleep(min(args.interval, deadline - time.monotonic()))
        elapsed = time.monotonic() - started
        rss = rss_mb()
        fds = open_fds()
        samples.append((elapsed, rss, fds))
        print(f"t={elapsed:.0f}s rss={rss:.1f}MB fds={fds} delta={rss - rss0:+.1f}MB")

    stop.set()
    for thread in threads:
        thread.join(timeout=30.0)

    # RSS slope by least squares over (t hours, rss).
    xs = [s[0] / 3600.0 for s in samples]
    ys = [s[1] for s in samples]
    n = len(samples)
    if n >= 2:
        mean_x = sum(xs) / n
        mean_y = sum(ys) / n
        denom = sum((x - mean_x) ** 2 for x in xs)
        slope = (
            sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=False))
            / denom
            if denom
            else 0.0
        )
    else:
        slope = 0.0
    growth = max(ys) - min(ys)
    fds_final = samples[-1][2]

    print(
        f"\nsoak end: samples={n} rss_slope_mb_per_hour={slope:.3f} growth={growth:.1f}MB"
    )
    print(f"fds start={fd0} end={fds_final}")
    ok = growth <= args.max_growth_mb
    print(f"{'PASS' if ok else 'FAIL'} RSS growth <= {args.max_growth_mb} MB")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
