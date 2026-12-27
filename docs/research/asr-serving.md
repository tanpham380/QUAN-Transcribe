# ASR serving research: how production projects structure the engine and streaming

Conclusion: production ASR servers converge on one model owner, VAD-first segmentation, and
windowed or buffered streaming; this repo should keep its scheduler shape and add 480 ms
chunked windows with 8-chunk left context for VieGem-ASR. Next action: adopt the design in
section 5.

Target model (fixed): 5CD-AI/VieGem-ASR, streaming CTC, encoder is EmbeddingGemma-2.
sample_rate 16000, frame_rate 25 (40 ms), d_model 768, n_layers 6, n_heads 12, ff_mult 4,
conv_kernel 15, vocab_size 21031, chunk_frames 12 (480 ms), dynamic_chunk true,
max_chunk_units 4, max_left_chunks 8 (3.84 s left context), layer_mix true, encoder_mode
top_k, lora r16 alpha 32 on q/k/v/post/ffw, head_mode trainable, head_cosine true.

## 1. Sources (URL and what was read)

- https://github.com/speaches-ai/speaches : README, server layout, feature list.
- src/speaches/main.py : FastAPI app, router registration, model preload on startup.
- src/speaches/routers/stt.py : /v1/audio/transcriptions, VAD-first flow, stream flag.
- src/speaches/executors/whisper.py : model manager, BatchedInferencePipeline, SSE events.
- src/speaches/executors/silero_vad_v5.py : Silero VAD v5, get_speech_timestamps, merge_segments.
- src/speaches/executors/shared/base_model_manager.py : refcount + TTL load/unload.
- src/speaches/realtime/input_audio_buffer.py and input_audio_buffer_event_router.py :
  live buffer, VAD turn detection, commit and transcribe.
- https://github.com/ggml-org/whisper.cpp/blob/master/examples/server/server.cpp : full server.
- https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/embedding_gemma2/ : class docs.
- https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/embedding_gemma2.py :
  full source, attention, PLE, audio tower.
- https://docs.vllm.ai/en/latest/contributing/model/transcription and
  https://docs.vllm.ai/en/latest/serving/online_serving/speech_to_text : audio serving, splitting.
- https://docs.vllm.ai/en/latest/models/supported_models : audio length caps and piece splitting.

## 2. Speaches (primary)

Server layout: one FastAPI process. Routers: chat, stt, models, misc, speech, speech_embedding,
vad, diarization, realtime (WebSocket and WebRTC). Realtime handles its own auth.
Models preload at startup when configured; otherwise load on first request.

Model worker: not a separate process. Each model family has a manager holding an OrderedDict of
loaded models. SelfDisposingModel wraps one model with a refcount and a TTL timer. A request
takes the model with a context manager; when the last ref drops, an idle timer unloads after TTL.
Concurrency is FastAPI async plus the thread pool; the model is shared, guarded by the refcount.

How audio reaches the model: the whole file is decoded at once, never incrementally.
/v1/audio/transcriptions always runs VAD first (min_silence_duration_ms 160,
max_speech_duration_s 30, copied from faster_whisper.transcribe), turns speech ranges into
clip_timestamps via merge_segments, then calls BatchedInferencePipeline.transcribe once.

Partial vs final: with stream=true the executor yields one TranscriptionTextDeltaEvent per
finished VAD segment, then a single TranscriptionTextDoneEvent with the joined text. Partials
are per-segment, not per-word, and arrive as the batched decoder completes each segment.

VAD and endpointing: Silero VAD v5 as its own model manager, 512-sample windows, threshold and
negative threshold, min/max speech and silence, speech padding. The realtime path runs VAD on
the last 3000 ms of the live buffer on every append, emits speech_started and speech_stopped,
and on stop rotates the buffer and transcribes the whole utterance in one call. Commit needs
at least 100 ms of audio.

Backpressure: none explicit. Requests queue inside the HTTP server; the model manager sheds by
refcount, not by queue depth. This is the weakest part and the part this repo already does better.

## 3. whisper.cpp server

Layout: one process, one whisper context, httplib HTTP server. Endpoints /inference, /load,
/health. /health returns 503 while the model is loading.

Concurrency: a single std::mutex serializes all inference. There is no queue cap and no shed;
requests wait inside httplib's thread pool. Backpressure is the mutex alone.

Chunking and left context: whisper_full_parallel processes in 30 s windows. audio_ctx limits
the audio context passed between windows; max_context limits carried text tokens. No true
streaming; segments appear via a callback when print_realtime is set.

VAD: optional, same parameter family as Speaches (threshold, min_speech 250 ms, min_silence
100 ms, max_speech, pad 30 ms, samples_overlap 0.1 s). Cancellation: an abort_callback checks
whether the client closed and returns 499.

Lesson for us: a single model owner plus a cancel-on-disconnect callback is enough for a small
server, but the unbounded mutex queue is what our bounded queue and 503 replace.

## 4. vLLM audio support

Whisper is served as an encoder-decoder. /v1/audio/transcriptions splits long audio into pieces
of at most one hour and refuses audio over 600 s by default. stream=true yields SSE deltas as
decoding proceeds. Concurrency is continuous batching capped by max_num_seqs; excess requests
wait in the waiting queue, which is vLLM's backpressure. Encoder outputs are cached across
decoder steps. Beam search works but is flagged inefficient.

Lesson: piece splitting at the endpoint plus a bounded sequence cap is the same shape as our
bulk path and our MaxRequests cap.

## 5. vLLM embedding_gemma2 (the target encoder)

> Correction (read 2026-12-26): this section describes the **Text Backbone** of
> `embedding_gemma2.py`, which `5CD-AI/VieGem-ASR` does **not** use. VieGem-ASR uses the
> **audio tower** (`model_type: gemma4_audio`, `Gemma4AudioModel`): a 12-layer Conformer with
> causal chunked attention, no PLE, no `_WINDOW_OFFSET`, no 5:1 sliding/full mix. The correct
> contract is in `docs/research/vllm-embedding-gemma2.md`. Keep the text-backbone facts below
> only as history.

From the docs page: bidirectional attention with sliding window offset, per-layer-embedding
(PLE) blocks, multimodal pooling model for text, vision, and audio.

From the source:
- Attention uses EncoderOnlyAttention with per_layer_sliding_window. _WINDOW_OFFSET is 1
  because HF masks |q-k| <= W while vLLM's encoder-only mask is <= W-1.
- Sliding window is per layer type; only sliding_attention layers get a window.
- PLE: per_layer_model_projection maps input embeddings to num_layers * hidden_per_layer,
  normalizes them, and each decoder layer gates its slice through a residual block.
- The audio tower is loaded from audio_config and wrapped in Gemma4MultimodalEmbedder.
- Audio enters as input_features plus a mask; the prompt reserves audio_seq_length + 2 tokens
  (boa and eoa markers).
- The model is a pooling model with MEAN sequence pooling. There is no autoregressive head.

What transfers to a CTC ASR head:
- The encoder is the reusable part. Replace MEAN pooling with a per-frame CTC head over the
  encoder output frames. One forward pass per window, greedy or beam CTC decode, no KV cache.
- Sliding window gives left context for free: a window of left chunks plus the new chunk is the
  unit of work. This matches our paged pool and our windowed pieces.
- PLE and layer_mix are encoder internals; they do not change the serving contract.
- LoRA r16 on q/k/v/post/ffw means one adapter set for all requests, so the decode signature
  stays (UseLM, BeamWidth, Language) with no per-request weight swap.
- head_cosine and trainable head fix the output layer; no sampling knobs beyond beam width.

## 6. Design for this repo

Go, stdlib-only, one model-owning scheduler goroutine in internal/scheduler, engine in
internal/engine, live session in internal/engine/live.go, inference boundary in
internal/inference.

### 6.1 Streaming algorithm, step by step

1. Buffer incoming audio. Cut it into 480 ms chunks: 12 frames, 7680 samples at 16 kHz.
   dynamic_chunk lets a chunk grow up to 4 units when speech is dense; keep 12-frame alignment
   at the start and end.
2. Decode each new chunk with left context of up to 8 previous chunks (3.84 s, 61440 samples).
   The forward window is at most 9 chunks, 108 frames, 69120 samples. conv_kernel 15 frames
   adds a small halo; carry one extra chunk of halo or accept the edge effect.
3. Emit the whole window text as a partial each step. Only the newest chunk's words can change.
4. Freeze rule: tokens for chunk i can still change while chunk i sits inside a later window.
   Chunk i leaves the window once chunk i+8 is decoded. Freeze chunk i's tokens then, or earlier
   at endpoint or flush. The current lastPartial comparison already approximates this; make the
   chunk boundary explicit so frozen text never moves.
5. Endpointing: keep the energy quiet-tail check. When the partial stops growing and the quiet
   tail reaches EndpointS, end the utterance. Run one final windowed decode over the whole
   buffer with the same 8-chunk left context, emit it as final, reset the buffer.
6. Hard cut at MaxUtteranceS at the quietest point, same as today.
7. Flush: decode the remainder with the same windowing and emit final. A flush after less than
   one chunk still returns its text.

### 6.2 Batching and coalescing rules from the model shape

- Signature stays (UseLM, BeamWidth, Language). LoRA is shared, so window geometry is not part
  of the signature; it is part of the piece.
- A piece's cost is its padded window, not its raw length. Pack budget must count window samples
  (left chunks plus piece), so short pieces are not dragged up by a long piece's window.
- max_chunk_units 4 caps chunks per forward unit. A bulk piece longer than the window is decoded
  as a sequence of overlapping windows, not one long pass.
- Interactive live steps stay single-piece and preempt bulk, as today. Bulk pieces coalesce only
  when signatures match and the padded window fits the budget.
- One adapter set means no per-request weight switching, so the hot path stays allocation-free
  and the paged pool is unchanged.

### 6.3 Changes to make

- internal/inference/inference.go : add a windowed streaming entry that takes a chunk and its
  left context, and put chunk geometry into Options.
- internal/engine/live.go : cut the buffer into 480 ms chunks, decode the 9-chunk window per
  step, freeze tokens at the chunk boundary, keep endpoint and flush.
- internal/engine/engine.go : wire ChunkSeconds and LeftChunks from Settings into the live
  session and the bulk piece window.
- internal/scheduler/scheduler.go : count padded window samples in the pack budget; leave the
  signature alone.
- internal/audio/audio.go : add a chunk-aligned splitter for 7680-sample chunks next to
  SplitWithOffsets.
- docs/rules/engine.md and docs/rules/asr.md : record the windowed streaming contract and the
  freeze rule, per the keep-in-sync rule.
