"""Exercise the live WebSocket path against a running server.

Speaks the OpenAI Realtime protocol on ``/v1/realtime``: negotiates the
session with ``session.update``, feeds 16 kHz mono PCM16 audio through
``input_audio_buffer.append`` in the same 0.48 s steps the browser client
uses, and prints every JSON event, so the live session surface is tested
against the real model rather than a stub.

    python scripts/ws_probe.py --url ws://127.0.0.1:8124/v1/realtime
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math

import websockets

SAMPLE_RATE = 16000


def tone(seconds: float, freq: float = 220.0) -> bytes:
    samples = [
        0.25 * math.sin(2 * math.pi * freq * i / SAMPLE_RATE)
        for i in range(int(seconds * SAMPLE_RATE))
    ]
    import numpy as np

    pcm = np.clip(np.array(samples, np.float32) * 32767.0, -32768, 32767).astype(
        np.int16
    )
    return pcm.tobytes()


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        default="ws://127.0.0.1:8124/v1/realtime",
    )
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()

    step = int(0.48 * SAMPLE_RATE)
    audio = tone(args.seconds)

    async with websockets.connect(args.url) as ws:
        print("created:", json.loads(await ws.recv())["type"])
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
        print("updated:", json.loads(await ws.recv())["type"])
        # Send every step first: the server decodes each frame on its model
        # thread and queues the events, so a tight recv between frames would
        # just time out on CPU. Draining afterwards reads them all in order.
        for offset in range(0, len(audio), step):
            block = audio[offset : offset + step]
            await ws.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(block).decode(),
                    }
                )
            )
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        while True:
            try:
                message = await asyncio.wait_for(ws.recv(), timeout=60)
            except TimeoutError:
                print("  (timed out waiting for the server)")
                break
            event = json.loads(message)
            text = event.get("transcript") or event.get("delta") or ""
            print(" ", event["type"], repr(text)[:48])
            if event["type"] == "session.closed":
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
