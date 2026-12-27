"""Export a QuanCTC / VieGem-ASR checkpoint to ONNX.

Inputs:  wav (B, L) float32, wav_lens (B,) int64.
Outputs: logits (B, T, V) float32, logit_lens (B,) int64.

LogMel lives inside the graph. The graph is the offline path (streaming=False),
which is what the bulk scheduler and the parity test exercise. The streaming
graph (streaming=True, left_chunks) is a separate export.

Legacy single-file usage:
    .venv-export/bin/python scripts/export_onnx.py [out.onnx]

Auto-export directory usage:
    python scripts/export_onnx.py --model /path/or/repo --out-dir /cache/onnx/key --quant fp32|int8

LogMel runs as a Conv1d over a real-DFT basis (quan_transcribe/features.py), not
unfold + torch.fft.rfft: the legacy exporter cannot trace unfold on a dynamic
input and cannot export rfft's complex tensor. See
docs/research/vllm-embedding-gemma2.md section 3.
"""

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import transformers.models.gemma4.modeling_gemma4 as g4

from quan_transcribe.transcriber import QuanTranscribe


def _manual_bidirectional_mask(
    config, inputs_embeds, attention_mask, and_mask_function=None, **kwargs
):
    """Build the chunked sliding-window + padding mask with arange, no vmap.

    transformers' create_bidirectional_mask uses functorch vmap, which neither
    the dynamo nor the TorchScript exporter can trace. This rebuilds the same
    mask (query attends key if key <= query and key >= query - left, and the
    key is not padding) so the graph traces.
    """
    _, t, _ = inputs_embeds.shape
    q = torch.arange(t, device=inputs_embeds.device)
    left = config.attention_context_left - 1
    # transformers keeps dist = q - kv in [0, left): the query and the left-1 keys
    # before it. kv > q - left is the strict form of that window.
    keep = (q[None, :] <= q[:, None]) & (q[None, :] > q[:, None] - left)
    if attention_mask is not None:
        keep = keep & attention_mask[:, None, None, :]
    return (~keep).to(torch.float32)


g4.create_bidirectional_mask = _manual_bidirectional_mask


def _manual_extract_block_context(self, hidden_states):
    """Gather overlapping context windows instead of unfolding the sequence dim.

    transformers' _extract_block_context pads then calls Tensor.unfold on the
    dynamic sequence dim, which the legacy exporter cannot trace. This builds
    the same (B, num_blocks, context_size, heads, dim) windows with an index
    gather: window b covers padded frames [b*chunk_size, b*chunk_size+context_size).
    """
    F = torch.nn.functional
    seq_len = hidden_states.shape[1]
    hidden_states = F.pad(
        hidden_states,
        (
            0,
            0,
            0,
            0,
            self.max_past_horizon,
            self.max_future_horizon + self.chunk_size - 1,
        ),
    )
    num_blocks = (seq_len + self.chunk_size - 1) // self.chunk_size
    block = torch.arange(num_blocks, device=hidden_states.device)[:, None]
    pos = torch.arange(self.context_size, device=hidden_states.device)[None, :]
    idx = block * self.chunk_size + pos  # (num_blocks, context_size)
    return hidden_states[:, idx]


g4.Gemma4AudioAttention._extract_block_context = _manual_extract_block_context


class ExportWrapper(torch.nn.Module):
    """Expose forward(wav, wav_lens) -> (logits, logit_lens) for the exporter."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, wav, wav_lens):
        logits, lens = self.model(wav, wav_lens, streaming=False, left_chunks=None)
        return logits, lens.to(torch.int64)


def _atomic_write_json(path: str, data) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _build_config(model_ref: str, asr: QuanTranscribe) -> dict:
    cfg: dict = {}
    if os.path.isdir(model_ref):
        src_cfg = os.path.join(model_ref, "config.json")
        if os.path.exists(src_cfg):
            with open(src_cfg, encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                cfg.update(loaded)
    mc = asr.model.cfg
    cfg.setdefault("model_type", "quan-ctc")
    cfg.setdefault("encoder_id", mc.encoder_id)
    cfg.setdefault("vocab_size", mc.vocab_size)
    cfg.setdefault("chunk_frames", mc.chunk_frames)
    cfg.setdefault("frame_rate", 25)
    cfg.setdefault("max_left_chunks", 8)
    cfg.setdefault("sample_rate", 16000)
    return cfg


def _link_or_copy_lm(model_ref: str, out_dir: str) -> None:
    if not os.path.isdir(model_ref):
        return
    src_lm = os.path.join(model_ref, "lm")
    dst_lm = os.path.join(out_dir, "lm")
    if not os.path.isdir(src_lm) or os.path.lexists(dst_lm):
        return
    try:
        os.symlink(os.path.abspath(src_lm), dst_lm)
    except OSError:
        shutil.copytree(src_lm, dst_lm)


def _export_fp32(model, out_path: str) -> None:
    wrapper = ExportWrapper(model)
    wav = torch.randn(1, 16000)
    wav_lens = torch.tensor([16000], dtype=torch.int64)
    tmp_path = out_path + ".tmp"
    try:
        torch.onnx.export(
            wrapper,
            (wav, wav_lens),
            tmp_path,
            input_names=["wav", "wav_lens"],
            output_names=["logits", "logit_lens"],
            dynamic_axes={
                "wav": {0: "batch", 1: "samples"},
                "wav_lens": {0: "batch"},
                "logits": {0: "batch", 1: "frames"},
                "logit_lens": {0: "batch"},
            },
            opset_version=18,
            do_constant_folding=True,
            dynamo=False,
        )
        os.replace(tmp_path, out_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _quantize_int8(fp32_path: str, int8_path: str) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    tmp_path = int8_path + ".tmp"
    try:
        quantize_dynamic(fp32_path, tmp_path, weight_type=QuantType.QInt8)
        os.replace(tmp_path, int8_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_model = (
        os.environ.get("VIEGEM_MODEL")
        or os.environ.get("MODEL_PATH")
        or "5CD-AI/VieGem-ASR"
    )
    ap = argparse.ArgumentParser(
        description="Export a QuanCTC / VieGem-ASR checkpoint to ONNX."
    )
    ap.add_argument(
        "out",
        nargs="?",
        default=None,
        help="Output .onnx path (legacy single-file mode)",
    )
    ap.add_argument(
        "--model",
        default=default_model,
        help="Hugging Face repo id or local checkpoint directory",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for model_*.onnx, vocab.json and config.json",
    )
    ap.add_argument(
        "--quant",
        choices=["fp32", "int8"],
        default="fp32",
        help="Target ONNX precision",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    token = os.environ.get("HF_TOKEN") or None
    asr = QuanTranscribe.from_pretrained(args.model, device="cpu", token=token)
    model = asr.model.float().eval()

    if args.out_dir:
        out_dir = os.path.abspath(args.out_dir)
        os.makedirs(out_dir, exist_ok=True)
        fp32_path = os.path.join(out_dir, "model_fp32.onnx")
        _export_fp32(model, fp32_path)
        size = os.path.getsize(fp32_path)
        print(f"exported {fp32_path} ({size / 1e6:.1f} MB)", flush=True)

        if args.quant == "int8":
            int8_path = os.path.join(out_dir, "model_int8.onnx")
            _quantize_int8(fp32_path, int8_path)
            os.remove(fp32_path)
            size_i8 = os.path.getsize(int8_path)
            print(f"quantized {int8_path} ({size_i8 / 1e6:.1f} MB)", flush=True)

        cfg_path = os.path.join(out_dir, "config.json")
        _atomic_write_json(cfg_path, _build_config(args.model, asr))
        print(f"exported {cfg_path}", flush=True)

        vocab_path = os.path.join(out_dir, "vocab.json")
    else:
        out_path = args.out or "viegem_asr_fp32.onnx"
        out_parent = os.path.dirname(os.path.abspath(out_path))
        os.makedirs(out_parent, exist_ok=True)
        _export_fp32(model, out_path)
        size = os.path.getsize(out_path)
        print(f"exported {out_path} ({size / 1e6:.1f} MB)", flush=True)

        if args.quant == "int8":
            stem = out_path[:-5] if out_path.endswith(".onnx") else out_path
            int8_path = f"{stem}_int8.onnx"
            _quantize_int8(out_path, int8_path)
            print(
                f"quantized {int8_path} ({os.path.getsize(int8_path) / 1e6:.1f} MB)",
                flush=True,
            )

        vocab_path = os.path.join(out_parent, "vocab.json")

    # Dump the CTC unit vocab next to the graph: unit 0 = blank, 1 = unk,
    # 2+i = gemma_ids[i]. The Go backend maps each unit to its piece string.
    pieces = asr.tokenizer.convert_ids_to_tokens(asr.gemma_ids)
    vocab = ["", "", *pieces]
    _atomic_write_json(vocab_path, vocab)
    print(f"exported {vocab_path} ({len(vocab)} units)", flush=True)

    if args.out_dir:
        _link_or_copy_lm(args.model, out_dir)


if __name__ == "__main__":
    main()
