# gemma4_audio + VieGem-ASR: the real encoder contract

Source read 2026-12-26, three files only:

- `5CD-AI/VieGem-ASR`: `asr/model.py`, `asr/features.py`, `asr/lm_decode.py` (HuggingFace raw).
- transformers: `models/gemma4/modeling_gemma4.py`, the `Gemma4Audio*` classes, and
  `models/gemma4/configuration_gemma4.py` for the `gemma4_audio` defaults.
- vLLM: `model_executor/models/gemma4_mm.py`, the `audio_tower` handling only.

Correction: the earlier note in this file described the **Text Backbone** of
`embedding_gemma2.py` (PLE, `_WINDOW_OFFSET = 1`, 5:1 sliding/full attention). VieGem-ASR does
not use it. It uses the **audio tower** of `google/embeddinggemma-2`. This note replaces that
analysis.

## 1. The real architecture

`5CD-AI/VieGem-ASR` (`config.json`: `model_type: viegem-asr`, `architectures: [CTCModel]`) is:

1. **LogMel** (`asr/features.py`): preemphasis 0, dither 0, input_scale 1.0; window and mel
   filters copied from the HF extractor; `log(mel_floor + mel)`. Batched, zero-padded to the
   batch max, with `wav_lens` giving the valid length. Frame extraction and the DFT run as a
   Conv1d over a real-DFT basis, not unfold + `torch.fft.rfft`: the legacy ONNX exporter cannot
   trace unfold on a dynamic input and cannot export rfft's complex tensor. The basis is the
   zero-padded real DFT of the windowed frame, so features match the rfft to FP32 rounding.
2. **Audio tower** (`model_type: gemma4_audio`, `Gemma4AudioModel`):
   - subsampling conv: two `Conv2d` layers, kernel (3,3), stride (2,2), pad 1, so mel frames
     T -> ceil(T/2) -> ceil(T/4). A 0.48 s chunk (48 mel frames at 100 Hz) becomes 12 encoder
     frames. Encoder rate 25 Hz.
   - 12 Conformer layers, `hidden 1024`, 8 heads. Each layer: two feed-forwards, chunked local
     attention with relative position bias, and a depthwise causal conv (`conv_kernel_size 5`).
   - chunked attention: `attention_chunk_size 12`, `attention_context_left 13` (12 frames of
     left context plus self), `attention_context_right 0`. **Causal, no look-ahead.** Logit
     soft-cap 50.0 via tanh; invalid keys masked with `attention_invalid_logits_value`.
   - `use_clipped_linears = true`: every linear clamps input and output against trained
     min/max buffers.
   - `output_proj`: Linear 1024 -> output_proj_dims, bias. (The ASR model bypasses it: it hooks
     the subsampler output and each layer's raw 1024-d output.)
3. **Layer mix** (`layer_mix: true`): learned softmax over 13 states (subsampler + 12 layers),
   mixing the raw 1024-d hidden states.
4. **Reader** (`d_model 768`, `n_layers 6`, `n_heads 12`, `ff_mult 4`, `conv_kernel 15`):
   LayerNorm + Linear 1024->768, causal depthwise conv (left pad 14), then 6 pre-norm
   transformer blocks with chunked self-attention (`chunk_mask`: query chunk i sees key chunks
   [i-8, i], `max_left_chunks 8`).
5. **CTC head**: to_text 768->512, cosine similarity against unit rows (init from Gemma input
   embeddings, `head_cosine: true`, learned `logit_scale`), plus bias, over 21,031 pieces
   (blank 0, unk 1). `greedy_decode` collapses repeats and blanks.
6. **Optional KenLM** (`asr/lm_decode.py`): CTC prefix beam search with word-level shallow
   fusion, 4-gram, alpha/beta per checkpoint.

vLLM serves the same tower through `gemma4_mm.py`: it loads `Gemma4AudioModel` from
transformers (`AutoModel.from_config(config.audio_config)`), replaces its linears with
`recursive_replace_linear` for quantisation, and feeds `input_features` plus
`input_features_mask`. The text backbone and its PLE are not in the audio path.

## 2. The two serving modes

### a) Offline / bulk (pieces up to 30 s)

One forward pass per piece, batched. The encoder runs its chunked attention over the whole
piece (blocks of 12 encoder frames, 12 frames of left context each); the reader runs its
chunked attention with the full left span. Pieces are padded to a common mel length and share
one graph call with a mask. This is the existing bulk path: the scheduler packs pieces by
decode signature, the graph runs one batched forward, and greedy or beam CTC decodes each row.
No cache, no windowing, no per-chunk state.

### b) Live streaming (chunk 0.48 s, 0 look-ahead)

A chunk is 48 mel frames = 12 encoder frames. The encoder is causal, so a chunk needs left
context but never right context. Two ways to serve it:

**(i) Stateful cache.** Keep per-session state across steps so a step computes only the new
chunk:

- per Conformer layer: depthwise conv cache of the last 4 frames of the layer input (12 layers
  x 4 x 1024 floats) and an attention K/V cache of the last 24 frames (12 left + 12 self, the
  blocked context window) (12 layers x 24 x 1024 x 2 floats);
- reader: pos_conv cache of the last 14 frames (the single depthwise conv runs once, before the
  6 blocks, so 14 x 768, not 6 x 14 x 768) and attention K/V cache of the last 96 frames
  (8 chunks) per block (6 x 96 x 768 x 2).

About 1.6 MB per session. Cost per step: one chunk forward, O(chunk), constant latency. Cost
elsewhere: cache plumbing in the ONNX graph (extra inputs and outputs per layer), session
state, reset on disconnect, harder export, harder parity.

**(ii) Windowed recompute (v1).** Re-decode a window of chunks each step and keep only the
newest chunk's text. The window must cover the real receptive field of the newest chunk.

Receptive field of the newest chunk's final text, counted in encoder frames (25 Hz):

- reader attention: query chunk i sees key chunks [i-8, i], so encoder frames [12i-96, 12i+11].
- reader pos_conv: causal kernel 15, left pad 14, so those frames need encoder frames back to
  [12i-110, 12i+11]. That is 110 frames of left context.
- encoder conv path: 12 layers x 4 frames (depthwise causal conv kernel 5) = 48 frames, so each
  encoder frame depends on 48 frames to its left. The oldest attended frame 12i-96 therefore
  reaches back to [12i-158, ...].

Exact window: 158 frames of left context = ceil(158/12) = 14 chunks, plus the chunk itself =
**15 chunks** (180 encoder frames, 720 mel frames, 7.2 s of audio) recomputed per step.

Practical window: the model was trained with `left_chunks` in [0, 8], so the 8-chunk attention
span is the learned context. The reader conv halo is 14 frames and reaches two chunks past the
attention's left edge (the oldest attended frame sits at the start of chunk i-8, and 14 frames
back lands in chunk i-10). A window of **left+2 = 10 chunks** (9 left + 1 new) therefore covers
the reader conv halo except its last 2 frames (80 ms), and truncates the encoder conv tail for
the oldest attended chunks. The truncation error is bounded and small: the attention already
truncates at 8 chunks and the conv weights at the tail are small. A window of left+3 = 11
chunks would cover the reader conv halo exactly; the parity experiment below decides whether the
extra chunk is worth it.

Recommendation: **v1 = windowed recompute with a 10-chunk window** (left+2), documented
truncation at the window's left edge. Move to the stateful cache (i) only if the latency
budget demands it; the cache is exact and O(chunk) but costs export complexity and session
state.

The freeze rule follows from causality: a chunk's text is final once it is the newest chunk in
the window; when the window slides past it, its audio moves to the session head and only the
final full-context decode can change it. There is no lookahead zone. `internal/engine/live.go`
implements this with a `left+2` chunk window for the transcript and the head for the final
decode.

## 3. Numeric traps when exporting `gemma4_audio` to ONNX

1. **`attention_invalid_logits_value = -1e9`.** FP16 max is 65504, so -1e9 overflows to -inf in
   FP16. The torch code already runs attention in FP32 (q/k/v cast to `.float()`, softmax in
   float32). In the graph, keep attention and softmax in FP32, or use -1e4 in FP16: the logit
   cap bounds valid logits to +/-50, so -1e4 is effectively -inf after softmax.
2. **`attention_logit_cap = 50.0`.** Soft-cap is `tanh(attn/50)*50`, with the cap a buffer.
   Export it exactly; do not fold it into the QK scale.
3. **`use_clipped_linears = true`.** Every ClippableLinear clamps input and output against
   trained min/max buffers (init +/-inf). The export must carry the clamp nodes and the buffer
   values; dropping them changes the numerics.
4. **dtype consistency between Conv and Linear.** The subsample conv casts hidden states to
   `conv.weight.dtype` before the conv; RMSNorm computes in FP32 and casts back; attention
   casts q/k/v to FP32. Keep all weights in one dtype for the parity run (FP32), then move to
   FP16 only after parity, with FP32 accumulation for attention, norm and softmax.
5. **q/k scales.** `q_scale = head_dim^-0.5 / log(2)`, `k_scale = log(1+e)/log(2)`, plus a
   learned per-dim `per_dim_scale` through softplus. Export the constants and the parameter.
6. **Semicausal padding and mask (`asr/features.py`).** LogMel zero-pads wav to the batch max;
   `wav_lens` gives the valid length; the mask is 1 for valid mel frames. The subsample conv
   multiplies hidden states by the mask before the conv and halves the mask per layer
   (`mask[:, ::2]`). The reader mask is `key_mask & chunk_mask | eye`: fully padded rows attend
   to themselves so they do not produce NaN. Mask convention everywhere: 1 = valid, 0 = pad.
7. **`relative_k_proj` is a plain Linear** (not Clippable) and the relative position embeddings
   are sinusoidal over `context_size = chunk + left - 1 + right`. Export them as buffers.

## 4. LogMel: in the graph or in Go

Put LogMel **in the graph**. The graph takes `wav` (B, L) float32 plus `wav_lens`, computes the
mel internally with the extractor's window and filterbank buffers, and outputs CTC logits
(B, T, V) plus `logit_lens` (B,) int64, the per-item count of valid frame logits. Reasons:

- parity is easier: one graph against the torch model, no separate mel step to match;
- the window and filterbank buffers stay in sync with the checkpoint;
- the Go caller passes raw samples, no FFT in Go (stdlib has none; a radix-2 FFT would need its
  own verification against torch anyway);
- the dynamic axis is the wav length, which the batched parity test already exercises.

## 5. KenLM decoder architecture

`asr/lm_decode.py` is CTC prefix beam search with word-level shallow fusion: a word is scored
when it completes, `score = log P_ctc + sum(alpha * ln P_lm(word | history) + beta)`, with an
`unk_offset` for words outside the unigram list and optional contextual biasing. It needs the
`kenlm` C++ library.

In Go:

- the graph outputs logits only; decoding stays on the Go side;
- a decoder package implements greedy CTC and the prefix beam search (about 130 lines of
  Python, a similar size in Go);
- the KenLM model (`.bin`) loads once at startup and is shared by all sessions; the unigram
  list and alpha/beta come from `lm_config.json`;
- `Options` already carries `UseLM` and `BeamWidth`, and the decode signature
  `(UseLM, BeamWidth, Language)` already coalesces pieces that decode the same way, so the LM
  path needs no scheduler change;
- KenLM bindings need cgo, so they live behind the `onnx` build tag or a separate `lm` tag,
  next to the ONNX backend, and the fake backend keeps tests cgo-free.

## 6. What the engine keeps

- The bulk path is unchanged: pack by signature, one batched forward, greedy or beam decode.
- The live path is the windowed recompute above; the freeze rule is causal.
- The decode signature stays `(UseLM, BeamWidth, Language)`; the LM is an option, not a new
  signature field.
- The graph contract: inputs `wav` + `wav_lens`, outputs `logits` + `logit_lens`; dynamic axes
  on batch and wav length; mask convention 1 = valid; attention and softmax in FP32; clipped
  linears and the logit cap exported exactly. LogMel is a Conv1d over a real-DFT basis (pure
  float32), not unfold + `torch.stft`/`rfft`, so the graph traces on a dynamic wav length.

## 7. Addendum: vLLM docs verification (read 2026-12-27)

Fetched https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/embedding_gemma2/ and
https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/gemma4_mm/ (latest developer
preview docs, accessed 2026-12-27).

Confirmed by the docs pages:

- The audio tower is loaded from `audio_config` via `AutoModel.from_config` and runs in eager
  mode while the language model uses the vLLM path (gemma4_mm page). This matches section 1.
- Audio sequence-length arithmetic: mel framing then two Conv2d subsampling layers, kernel 3,
  stride 2, semicausal padding top 1 bottom 1, capped at `audio_seq_length`
  (`Gemma4ProcessingInfo._compute_audio_num_tokens`). This is the 4x subsampling of section 1
  (T -> ceil(T/2) -> ceil(T/4)).
- `Gemma4AudioInputs` dimensions: bn (batch x audios), s (MEL spectrogram frames), f (MEL
  bins). Matches the `input_features` plus mask contract of section 1.
- The embedding_gemma2 page confirms the text-backbone facts kept as history in
  `docs/research/asr-serving.md` section 5: bidirectional attention with sliding window
  offset, PLE blocks, and a pooling model supporting text, vision, and audio.

Not covered by the docs pages, unchanged and still sourced from transformers and the
VieGem-ASR `model.py` listed at the top of this file:

- 12 Conformer layers, hidden 1024, 8 heads; chunked attention with chunk 12, left 13,
  right 0; clipped linears; layer mix; the reader; the CTC head. The vLLM docs describe the
  pooling embedding model, not the ASR head. No correction needed.

One naming note: the audio tower lives in vLLM's `gemma4_mm.py` (`Gemma4Audio*` classes);
`embedding_gemma2.py` is the text backbone plus the multimodal wrapper. Section 1 already
says the audio path is served through `gemma4_mm.py`.

## 8. Short-file syllable loss and the decode-boundary pad (2026-12-27)

Symptom: 1-2 s uploads drop syllables. Two edge effects in the immutable oracle cause it:

- `features.py::LogMel.forward` masks any mel frame whose `frame_end` passes the real
  length, so a file whose length is not a whole number of 160-sample hops loses its last
  partial frame — the tail of the final syllable.
- A piece at the head of the timeline starts at the file edge, where the encoder's chunked
  attention and 48-frame conv path have no left history; the first syllable is degraded.

Fix, learned from vLLM padding multimodal inputs to a defined, masked context: pad at the
decode boundary, never in the cutter. `app/audio.py::pad_for_decode(wav, start, end)` gives
a head piece one chunk (7680 samples) of lead-in, appends one whole mel frame (320 samples)
of tail silence, and rounds the length up to the mel hop. `split_with_offsets` stays a pure,
lossless cutter so cut points keep lockstep with `split_quiet`. The engine calls
`pad_for_decode` in `transcribe_job` (bulk pieces) and `LiveSession._final` (endpoint,
hard-cut, flush); the per-step window decode is left unpadded so window geometry stays exact.
Reported timestamps keep the original span. Unverified against the real model: no GPU in the
test env, so the fix is proven by unit tests on the padding, not by a WER run.