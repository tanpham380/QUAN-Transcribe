# Inference library rules

`quan_transcribe/` is the upstream inference library. It stays in this repo as the semantics reference for the Go port and the source of the ONNX export. It is **excluded from `ruff`** on purpose (`pyproject.toml` → `[tool.ruff] exclude`). Do not add it to the lint targets and do not reformat it.

## Two checkpoint layouts

`from_pretrained` accepts either:

| layout | files | example |
|---|---|---|
| safetensors | `config.json` + `units.json` + `model.safetensors` | `qnguyen3/QUAN-Transcribe-1.0` |
| torch | one `*.pt` holding `model`, `model_config`, `gemma_ids` | `5CD-AI/VieGem-ASR` |

The format is detected from the files present, so no flag is needed. Both paths share everything except what the loader reads: `head_cosine` in the config selects a cosine-similarity output head (with a learned `logit_scale`) instead of a dot product, and the number of unit rows follows `vocab_size`.

Each family keeps the beam-search weights it was tuned with (α 0.3 / β 1.0 for QUAN-Transcribe-1.0, α 0.35 / β 1.5 for VieGem-ASR); `lm_config.json` overrides them when present.

A checkpoint using an architecture feature this package does not implement (for example a LoRA-adapted encoder) must fail with a `checkpoint does not match the model` message naming the unexpected keys — never silently produce garbage.

## The model is CTC

One forward pass per piece. No autoregressive decoding, no KV cache, no incremental state across calls. `greedy_decode` collapses repeats and blanks.

## The checkpoint: 5CD-AI/VieGem-ASR

The original model is `5CD-AI/VieGem-ASR` (https://huggingface.co/5CD-AI/VieGem-ASR), a streaming CTC model. Its audio encoder is the **audio tower** of Google's EmbeddingGemma-2 (`encoder_id: google/embeddinggemma-2`): `model_type: gemma4_audio`, a 12-layer Conformer (`hidden 1024`, 8 heads, `conv_kernel_size 5`, chunked causal attention with `attention_chunk_size 12`, `attention_context_left 13`, `attention_context_right 0`, subsampling conv 4×). On top sits a 6-layer Reader Transformer (`d_model 768`, 12 heads, chunked attention, causal depthwise conv `conv_kernel 15`), a learned softmax mix of the subsampler plus all 12 layer outputs (`layer_mix`), and a CTC head over 21,031 Gemma tokenizer pieces. vLLM serves the same tower through `gemma4_mm.py`, which loads `Gemma4AudioModel` from transformers and replaces its linears. The engine and the algorithm are built around the checkpoint's `config.json`:

| field | value | what it fixes in this repo |
|---|---|---|
| `sample_rate` | 16000 | `audio.SampleRate` |
| `frame_rate` | 25 | one frame is 40 ms; the CTC head emits one token slot per frame |
| `chunk_frames` | 12 | one streaming chunk is 480 ms (`DefaultStreamStepS`) |
| `max_left_chunks` | 8 | 3.84 s of left context per step (`DefaultLeftChunks`) |
| `dynamic_chunk`, `max_chunk_units` | true, 4 | the encoder may pack up to 4 chunks per forward pass |
| `vocab_size` | 21031 | the CTC head's output width, blank included |
| `d_model`, `n_layers`, `n_heads`, `ff_mult`, `conv_kernel` | 768, 6, 12, 4, 15 | the **Reader** shape (not the encoder's); the ONNX graph must match it |
| `head_cosine`, `head_mode` | true, trainable | cosine-similarity head with a learned logit scale |
| `lora_r`, `lora_alpha`, `lora_targets` | 16, 32, q/k/v/post/ffw | the encoder is LoRA-adapted; the export must fold or carry the adapters |

Do not hard-code these numbers in Go code paths that the config does not own: the config package owns the step and left-context defaults, and the ONNX backend owns the graph shape. The encoder's algorithmic contract (causal chunked attention, the numeric traps of `gemma4_audio`, mel + mask inputs, the two serving modes) is written up in `docs/research/vllm-embedding-gemma2.md`.

## Feature extractor

`features.py` computes log-mel in torch so it can run batched on the GPU. It must stay **numerically identical** to the HF extractor, which is a per-utterance numpy loop. The window and mel filters are copied from the extractor; the asserts in `LogMel.__init__` guard the extractor settings the implementation assumes. Do not relax them.

## Cut points

`audio.py::split_quiet` is the reference. `app/audio.py` mirrors it cut-for-cut so API timestamps line up with what the model decoded. Change one, change the other.

## Streaming

`live.py::LiveSession` re-decodes the current utterance in streaming mode each time a new chunk arrives. A chunk is `chunk_frames` frames at `frame_rate`: 12 frames at 25 Hz, 480 ms. Streaming never looks more than one chunk ahead of the newest audio, but it always carries up to `max_left_chunks` chunks of left context (8 chunks, 3.84 s), so the encoder sees the same window it saw at training time. Text from finished chunks stays put and only the newest words can change. An utterance ends after a pause with no new tokens, then is decoded once more with full context.

The Python boundary makes the window explicit: `LiveSession.accept` takes one window and
returns one transcript per chunk in the window. The encoder is causal (`attention_context_right
= 0`), so the window carries left context only, no lookahead. A chunk's text is final once it is
the newest chunk in the window; when the window slides past it, its audio moves to the session
head and only the final full-context decode can change it. The last entry of the window is
the only mutable one. The recompute window is `left+2` chunks (the new chunk, its left context, and one
chunk of conv halo); `app/engine.py::LiveSession` implements it and keeps the frozen audio in the
session head for the final decode.

CTC results join across chunk boundaries by collapsing repeats and blanks over the concatenated
frame sequence, not per chunk: a symbol repeated across the boundary stays one token. A syllable
or tone mark split by a boundary can therefore appear twice in a partial; the endpoint and flush
decode the whole utterance with full context and replace the partials, so the final text never
carries the split.

## Optional dependency

`kenlm` is an extra (`pip install '.[lm]'`), built from source and needing a C++ compiler. Import it lazily inside `KenLMDecoder.__init__` and inside `decode`.