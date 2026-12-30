"""Stage 2 real-model smoke: HTTP chunking_strategy + /v1/realtime negotiation.

Runs the real app against the mounted checkpoint, then exercises the new wire
surface end to end:

- HTTP ``POST /v1/audio/transcriptions`` with ``chunking_strategy`` auto,
  server_vad, and an invalid value (400).
- WS ``/v1/realtime``: ``session.created`` -> ``session.update`` ->
  ``session.updated``, audio append, ``commit``, and ``clear``.

    docker run --rm -v "$PWD:/work" -e MODEL_PATH=5CD-AI/VieGem-ASR \
      --entrypoint python phamthanhtanlop92/quan-asr:v1.0.2.7-cpu \
      scripts/stage2_smoke.py
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import sys
import threading
import time
import urllib.request
import uuid
import wave

import numpy as np
import uvicorn
import websockets

# The image installs the ``app`` package into site-packages. Running this
# script from ``scripts/`` puts ``scripts/`` first on sys.path, so prepend the
# repo root to make the working tree's ``app`` win over the installed copy.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

HOST = "127.0.0.1"
PORT = 8765
BASE = f"http://{HOST}:{PORT}"
WS_URL = f"ws://{HOST}:{PORT}/v1/realtime"

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}" + (f" :: {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def tone_wav(seconds: float = 2.0, freq: float = 220.0, sr: int = 16000) -> bytes:
    n = int(seconds * sr)
    samples = (0.3 * np.sin(2 * math.pi * freq * np.arange(n) / sr)).astype(np.float32)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def post_transcription(wav: bytes, fields: dict[str, str]) -> tuple[int, dict]:
    boundary = uuid.uuid4().hex
    body = io.BytesIO()
    for key, value in fields.items():
        body.write(f"--{boundary}\r\n".encode())
        body.write(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode())
        body.write(f"{value}\r\n".encode())
    body.write(f"--{boundary}\r\n".encode())
    body.write(b'Content-Disposition: form-data; name="file"; filename="a.wav"\r\n')
    body.write(b"Content-Type: audio/wav\r\n\r\n")
    body.write(wav)
    body.write(f"\r\n--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        f"{BASE}/v1/audio/transcriptions",
        data=body.getvalue(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


async def ws_smoke() -> None:
    async with websockets.connect(WS_URL) as ws:
        created = json.loads(await ws.recv())
        check("session.created type", created["type"] == "session.created")
        session = created["session"]
        check("session id", session["id"].startswith("sess_"))
        check("input_audio_format default", session["input_audio_format"] == "pcm16")
        check(
            "turn_detection default", session["turn_detection"]["type"] == "server_vad"
        )

        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": 0.6,
                            "silence_duration_ms": 500,
                        }
                    },
                }
            )
        )
        updated = json.loads(await ws.recv())
        check("session.updated type", updated["type"] == "session.updated")
        check(
            "negotiated threshold",
            updated["session"]["turn_detection"]["threshold"] == 0.6,
        )

        pcm = (
            0.3
            * np.sin(2 * math.pi * 220.0 * np.arange(int(1.0 * 16000)) / 16000)
            * 32767
        ).astype(np.int16)
        audio = base64.b64encode(pcm.tobytes()).decode()
        await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": audio}))
        # Drain until we see a completed event for this utterance.
        saw_completed = False
        for _ in range(40):
            event = json.loads(await ws.recv())
            if event["type"] == "conversation.item.input_audio_transcription.completed":
                saw_completed = True
                check(
                    "completed carries item_id",
                    event.get("item_id", "").startswith("item_"),
                )
                break
        check("utterance completed", saw_completed)

        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        saw_committed = False
        for _ in range(20):
            event = json.loads(await ws.recv())
            if event["type"] == "input_audio_buffer.committed":
                saw_committed = True
                break
        check("commit acknowledged", saw_committed)

        await ws.send(json.dumps({"type": "input_audio_buffer.clear"}))
        cleared = json.loads(await ws.recv())
        check("clear acknowledged", cleared["type"] == "input_audio_buffer.cleared")


def wait_ready(timeout: float = 300.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE}/health?ready=true", timeout=5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def main() -> int:
    from app import server

    config = uvicorn.Config(server.app, host=HOST, port=PORT, log_level="warning")
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()

    if not wait_ready():
        print("server never became ready")
        return 1

    wav = tone_wav()
    print("HTTP chunking_strategy:")
    status, body = post_transcription(wav, {"chunking_strategy": "auto"})
    check("auto -> 200", status == 200, f"status={status}")
    check("auto has text", isinstance(body.get("text"), str))

    status, body = post_transcription(
        wav,
        {
            "chunking_strategy": json.dumps(
                {
                    "type": "server_vad",
                    "threshold": 0.6,
                    "prefix_padding_ms": 300,
                    "silence_duration_ms": 500,
                }
            )
        },
    )
    check("server_vad -> 200", status == 200, f"status={status}")

    status, body = post_transcription(
        wav, {"chunking_strategy": '{"type":"server_vad","threshold":1.5}'}
    )
    check("invalid -> 400", status == 400, f"status={status}")
    check(
        "invalid error envelope",
        body.get("error", {}).get("param") == "chunking_strategy.threshold",
    )

    print("WS /v1/realtime:")
    import asyncio

    asyncio.run(ws_smoke())

    print()
    if FAILURES:
        print(f"FAILED {len(FAILURES)}: {FAILURES}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
