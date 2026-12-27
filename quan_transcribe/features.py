"""Batched log-mel features, numerically matching the EmbeddingGemma 2 audio feature extractor.

The HF extractor is a per-utterance numpy loop; this computes the exact same thing in torch so it can run batched
on the GPU (window and mel filters are copied from the extractor).

Frame extraction and the DFT run as a Conv1d over a real-DFT basis instead of unfold + torch.fft.rfft. The legacy
ONNX exporter cannot trace unfold on a dynamically-sized input, and rfft yields a complex tensor it cannot export
either. The basis is the zero-padded real DFT of the windowed frame, so the features match the rfft they replace to
FP32 rounding.
"""

import math

import torch
import torch.nn as nn
from transformers import AutoFeatureExtractor


class LogMel(nn.Module):
    def __init__(self, model_id: str):
        super().__init__()
        fe = AutoFeatureExtractor.from_pretrained(model_id)
        assert fe.preemphasis == 0.0 and fe.dither == 0.0 and fe.input_scale_factor == 1.0
        assert fe.per_bin_mean is None and fe.per_bin_stddev is None
        self.sampling_rate = fe.sampling_rate
        self.frame_length = fe.frame_length  # 320
        self.hop_length = fe.hop_length  # 160
        self.fft_length = fe.fft_length  # 512
        self.mel_floor = float(fe.mel_floor)
        self.n_bins = self.fft_length // 2 + 1  # 257
        window = torch.tensor(fe.window, dtype=torch.float32)
        self.register_buffer("mel_filters", torch.tensor(fe.mel_filters, dtype=torch.float32), persistent=False)
        # Real-DFT basis folded with the analysis window: rows [cos; sin], shape (2*n_bins, frame_length).
        # Row k gives sum_n frame[n]*window[n]*cos(2*pi*k*n/fft_length); the sin rows give the imaginary part.
        k = torch.arange(self.n_bins, dtype=torch.float32)
        n = torch.arange(self.frame_length, dtype=torch.float32)
        angle = (2 * math.pi / self.fft_length) * k[:, None] * n[None, :]
        basis = torch.cat([torch.cos(angle), torch.sin(angle)], dim=0) * window
        self.register_buffer("dft_basis", basis, persistent=False)

    @torch.no_grad()
    def forward(self, wav: torch.Tensor, wav_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """wav: (B, L) float32 in [-1, 1], zero padded. Returns features (B, T, 128) and mask (B, T)."""
        pad_left = self.frame_length // 2
        wav = torch.nn.functional.pad(wav.float(), (pad_left, 0))
        # Conv1d: one channel in, 2*n_bins channels out, stride = hop. Frame i is wav[i*hop : i*hop+frame_length].
        spec = torch.nn.functional.conv1d(wav.unsqueeze(1), self.dft_basis.unsqueeze(1), stride=self.hop_length)
        spec = spec.transpose(1, 2)  # (B, T, 2*n_bins)
        real, imag = spec[..., : self.n_bins], spec[..., self.n_bins :]
        spec = torch.sqrt(real * real + imag * imag)  # (B, T, n_bins)
        feats = torch.log(spec @ self.mel_filters + self.mel_floor)
        num_frames = feats.shape[1]
        frame_end = torch.arange(num_frames, device=wav.device) * self.hop_length + self.frame_length
        mask = frame_end[None, :] < (wav_lens[:, None] + pad_left)
        return feats * mask[..., None], mask
