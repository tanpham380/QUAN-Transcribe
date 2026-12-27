# Native output contract

The model's output reaches the client unfiltered. This is the one contract the server must never break.

## The contract

- The CTC model emits lowercase Vietnamese without punctuation, numbers spelled as words. That string IS the response.
- No punctuation, capitalization, ITN or phoneme stage exists. Do not add one without a decision recorded here.
- Every path carries the same text: buffered HTTP (`text`, `json`, `verbose_json`, `srt`, `vtt`), SSE (`transcript.text.delta`, `transcript.text.segment`, `transcript.text.done`), and WebSocket.
- Segment merging (`MergeSegmentsBySentence`) joins pieces at non-pause boundaries. It moves text between segments; it does not edit characters.
- Speaker diarization is metadata, never text. `Segment.Speaker` rides along on
  segments and events; `verbose_json` and the SSE/WS events carry it as a
  separate `speaker` field. Only `srt` and `vtt`, when diarization is on, prefix
  the line with `[SPEAKER_xx] `; with diarization off the subtitle text stays raw.

## Why this shape

Reference systems agree: OpenAI's STT API has no postprocess parameters and documents formatting as a separate client step; Riva ASR's punctuation model defaults to false; Speaches returns segment texts joined and stripped. Server-side output filtering is the outlier.

## Verifying

- Grep the response path for filter vocabulary (`punctuat|capitaliz|ITN|phoneme`). Comments explaining the absence are fine; code is not.
- Tests assert exact equality: the fake model's text appears byte-for-byte in every response path.
- A new processing stage requires an explicit decision recorded here first.
