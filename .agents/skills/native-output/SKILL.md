---
name: native-output
description: The native output contract for the Python ASR server and how to verify it. Use when touching app/formats.py, app/server.py, SSE/WebSocket payloads, or any text-processing stage.
---

# Native output contract

The server returns the model's exact raw transcript. Nothing between the model and the client may edit characters.

## The contract

- The CTC model emits lowercase Vietnamese without punctuation, numbers spelled as words. That string IS the response.
- No punctuation, capitalization, ITN (inverse text normalization), or phoneme stage exists. Do not add one without a decision recorded in `docs/rules/native-output.md`.
- Every path carries the exact same text: buffered HTTP (`text`, `json`, `verbose_json`, `srt`, `vtt`), SSE (`transcript.text.delta`, `transcript.text.segment`, `transcript.text.done`), and WebSocket.
- Segment merging joins pieces at non-pause boundaries without editing characters and without crossing speaker changes.
- Speaker diarization is metadata (`speaker` field). Only `srt` and `vtt`, when diarization is enabled, prefix the subtitle line with `[SPEAKER_xx] `.

## Verify

- Grep `app/` response paths for filter vocabulary (`punctuat|capitaliz|ITN|phoneme`). Comments explaining the absence are fine; code is not.
- Assert exact equality in `pytest`: the fake model's string appears byte-for-byte in buffered HTTP, SSE, and WebSocket responses.
- Record any new output-processing decision in `docs/rules/native-output.md` before coding it.
