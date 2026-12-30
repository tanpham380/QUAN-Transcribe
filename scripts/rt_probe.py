"""Measure the live WebSocket path the way a call center drives it.

Feeds a real recording at real-time pace over ``/v1/realtime`` (the OpenAI
Realtime transcription endpoint) and reports what an agent feels: time to
first partial (TTFT), per-step decode latency (p50/p95), and the wall-clock
speed of the live session (RTFx). With ``--streams N`` it runs N concurrent
sessions to show what the worker holds under load.

    .venv-test/bin/python scripts/rt_probe.py --url ws://host/v1/realtime --api-key K --file sales.mp3 --streams 8
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import statistics
import time

import numpy as np
import soundfile as sf
import websockets

SAMPLE_RATE = 16000
STEP = int(0.48 * SAMPLE_RATE)
#: Event types that carry transcript text.
TEXT_EVENTS = (
    "conversation.item.input_audio_transcription.delta",
    "conversation.item.input_audio_transcription.completed",
)


def load_audio(path: str) -> np.ndarray:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    if data.shape[1] > 1:
        data = data.mean(axis=1, keepdims=True)
    mono = data[:, 0]
    if sr != SAMPLE_RATE:
        # linear resample; the probe only needs roughly real audio
        n = int(len(mono) * SAMPLE_RATE / sr)
        mono = np.interp(np.linspace(0, len(mono), n), np.arange(len(mono)), mono)
    return mono.astype(np.float32)


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


async def one_stream(
    url: str, samples: np.ndarray, results: list[dict], index: int, headers: dict
) -> None:
    step_times: list[float] = []
    ttft: float | None = None
    first_text = ""
    final = ""
    async with websockets.connect(url, additional_headers=headers) as ws:
        await ws.recv()  # session.created
        # Negotiate the session the way an OpenAI Realtime client does.
        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": 0.5,
                            "prefix_padding_ms": 300,
                            "silence_duration_ms": 800,
                        }
                    },
                }
            )
        )
        await ws.recv()  # session.updated
        start = time.monotonic()
        for offset in range(0, len(samples), STEP):
            block = samples[offset : offset + STEP]
            pcm = np.clip(block * 32767.0, -32768, 32767).astype(np.int16)
            audio = base64.b64encode(pcm.tobytes()).decode()
            sent = time.monotonic()
            await ws.send(
                json.dumps({"type": "input_audio_buffer.append", "audio": audio})
            )
            try:
                # One append can produce several events; read until this step's
                # text lands (or the step simply produced nothing yet).
                while True:
                    msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
                    event = json.loads(msg)
                    etype = event["type"]
                    if etype in TEXT_EVENTS:
                        step_times.append(time.monotonic() - sent)
                        if ttft is None:
                            ttft = time.monotonic() - start
                            first_text = event.get("delta") or event.get(
                                "transcript", ""
                            )
                        if etype.endswith("completed"):
                            final = event.get("transcript", "")
                        break
                    if etype == "error":
                        step_times.append(time.monotonic() - sent)
                        break
            except TimeoutError:
                step_times.append(time.monotonic() - sent)
            elapsed = time.monotonic() - sent
            if elapsed < 0.48:
                await asyncio.sleep(0.48 - elapsed)
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        while True:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=30.0)
            except TimeoutError:
                break
            event = json.loads(msg)
            if event["type"] == "conversation.item.input_audio_transcription.completed":
                final = event.get("transcript", "") or final
    results.append(
        {
            "index": index,
            "ttft": ttft,
            "steps": step_times,
            "wall": time.monotonic() - start,
            "audio": len(samples) / SAMPLE_RATE,
            "final": final,
            "first": first_text,
        }
    )


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--file", required=True)
    parser.add_argument("--streams", type=int, default=1)
    args = parser.parse_args()

    url = args.url
    headers = {}
    if args.api_key:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}api_key={args.api_key}"
        headers["Authorization"] = f"Bearer {args.api_key}"

    samples = load_audio(args.file)
    results: list[dict] = []
    started = time.monotonic()
    await asyncio.gather(
        *(one_stream(url, samples, results, i, headers) for i in range(args.streams))
    )
    wall = time.monotonic() - started

    steps = [t for r in results for t in r["steps"]]
    ttfts = [r["ttft"] for r in results if r["ttft"] is not None]
    audio = results[0]["audio"] if results else 0.0
    print(f"streams={args.streams} audio={audio:.1f}s wall={wall:.1f}s")
    if ttfts:
        print(
            f"ttft p50={statistics.median(ttfts) * 1000:.0f}ms max={max(ttfts) * 1000:.0f}ms"
        )
    if steps:
        print(
            f"step p50={pct(steps, 0.5) * 1000:.0f}ms p95={pct(steps, 0.95) * 1000:.0f}ms "
            f"max={pct(steps, 1.0) * 1000:.0f}ms"
        )
    print(
        f"live RTFx={audio * len(results) / wall:.2f} (audio seconds per wall second)"
    )
    for r in results[:4]:
        print(f"  [{r['index']}] first={r['first']!r} final={r['final'][:60]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
