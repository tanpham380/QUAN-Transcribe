---
license: mit
language:
- vi
- en
tags:
- automatic-speech-recognition
- asr
- vietnamese
- ctc
- onnx
- streaming
base_model:
- google/embeddinggemma-2
- 5CD-AI/VieGem-ASR
pipeline_tag: automatic-speech-recognition
---

# VieGem-ASR ONNX (FP32 + INT8)

Vietnamese automatic speech recognition, exported to ONNX (opset 18) from the
`5CD-AI/VieGem-ASR` checkpoint. It recognises Vietnamese and English
code-switching. One forward pass per audio piece: raw 16 kHz mono wav in,
per-frame CTC logits out. LogMel, the encoder, the reader and the CTC head all
live inside the graph; there is no autoregressive decoder.

Served by a pure-Go server with an OpenAI-compatible API, SSE and WebSocket
streaming, and a GPUStack backend manifest:

- GitHub: <https://github.com/tanpham380/QUAN-Transcribe>
- Docker images: <https://hub.docker.com/r/phamthanhtanlop92/quan-asr>
  (CPU `latest-onnx`, CUDA `latest-gpu-onnx`)

## Model description

- Encoder: gemma4_audio tower, 12-layer Conformer, hidden 1024, causal chunked
  attention (480 ms chunks, 8 chunks of left context, no look-ahead).
- Reader: 6 pre-norm transformer layers (d=768) with a single causal depthwise
  conv (kernel 15).
- Head: CTC over 21031 units (0 = blank, 1 = unk, 2+i = Gemma tokenizer piece i).
- Outputs: `logits (B, T, V)` float32 and `logit_lens (B,)` int64 (valid frame
  count per item).

## Files

- `viegem_asr_fp32.onnx` - the graph, FP32. The reference; GPU (CUDA EP) and CPU.
- `viegem_asr_fp16.onnx` - the half-precision graph. The Go server picks it when
  `ONNX_QUANT=fp16`.
- `viegem_asr_int8.onnx` - the INT8-quantised graph for CPU. The Go server picks
  it when `ONNX_QUANT=int8`.

When `ONNX_QUANT` is unset the choice is automatic: a CPU worker picks the INT8
graph, a GPU worker the FP16 one, each falling back to FP32 when the file is
absent.
- `vocab.json` - unit index to text piece (21031 entries).
- `lm/viegem_lm.bin` - optional word-level 4-gram KenLM for beam-search decoding.
- `lm/viegem_lm.unigrams.txt` - the LM's vocabulary, for unknown-word penalties.

## Serve with the Go server

CPU:

```bash
docker run --rm -p 8000:8000 -v "$PWD:/models:ro" \
  phamthanhtanlop92/quan-asr:latest-onnx
```

GPU:

```bash
docker run --rm --gpus all -p 8000:8000 -v "$PWD:/models:ro" \
  phamthanhtanlop92/quan-asr:latest-gpu-onnx
```

The server reads the model directory and finds the graph inside it, picking the
precision automatically (INT8 on CPU, FP16 on GPU). Set `ONNX_QUANT` only to
override.

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F model=viegem-asr-onnx -F file=@audio.mp3
# {"text":"xin chào tôi tên là nam"}
```

On GPUStack, import `deploy/gpustack-backend.yaml` from the GitHub repo and
point the model source at this repo.

## Use the graph directly

```python
import onnxruntime as ort, numpy as np

sess = ort.InferenceSession("viegem_asr_fp32.onnx", providers=["CPUExecutionProvider"])
wav = np.zeros((1, 16000), dtype=np.float32)   # 1 s of 16 kHz mono
lens = np.array([16000], dtype=np.int64)
logits, logit_lens = sess.run(None, {"wav": wav, "wav_lens": lens})
```

Greedy decode: argmax over frames, collapse repeats, drop blank, then map unit
ids to text via `vocab.json` (concatenate pieces, turn the word-boundary marker
into a space, trim).

## Language model (optional)

The graph decodes greedily on its own. For lower word error rate, fuse the 4-gram
KenLM in `lm/` with CTC prefix beam search (shallow fusion): score a completed
word as `log P_ctc(prefix) + alpha * ln P_lm(word) + beta`. Load it with
`kenlm.Model("lm/viegem_lm.bin")` and the unit pieces from `vocab.json`. The Go
server has this on by default.

## Evaluation

Parity against the PyTorch checkpoint: single-item logits match to 4e-5, batched
item 0 matches single exactly on ONNX, padding never leaks, and a 10/15-chunk
window reproduces the newest chunk's argmax exactly.

## Limitations

FP32 is the reference graph and serves GPU and CPU. The FP16 and INT8 variants
trade precision for size and speed; select one with `ONNX_QUANT`. The exported
graph is the offline path; streaming is windowed recompute on the server side.