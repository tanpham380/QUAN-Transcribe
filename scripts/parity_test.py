"""Parity and window experiments for the exported VieGem-ASR ONNX graph.

Requires the graph from scripts/export_onnx.py and onnxruntime in the venv.

Checks:
  1. single(A): torch logits == ONNX logits (max abs diff, argmax agreement).
  2. batch([A, B_padded])[0] == single(A): padding must not change item 0, on
     logits and on the CTC argmax sequence, for both the torch and ONNX runs.
  3. pad leak: adding padding frames to B leaves A's logits unchanged, in both
     the torch and ONNX runs (the reader's causal conv must not see them).
  4. logit_lens: the ONNX logit_lens equals the torch logit_lens exactly, and is
     the same for A whether A is run alone, batched, or batched with extra pad.
  5. window experiment: full audio vs a 10-chunk window vs a 15-chunk window,
     compared on the newest chunk's logits and greedy transcript.

Usage:
    .venv-export/bin/python scripts/parity_test.py [graph.onnx]
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from quan_transcribe.transcriber import QuanTranscribe

GRAPH = sys.argv[1] if len(sys.argv) > 1 else "viegem_asr_fp32.onnx"
MODEL = os.environ.get("VIEGEM_MODEL", "5CD-AI/VieGem-ASR")
SR = 16000
CHUNK = 7680  # 480 ms at 16 kHz
BLANK = 0


def greedy(logits: np.ndarray, lens: np.ndarray) -> list[list[int]]:
    out = []
    for b in range(logits.shape[0]):
        seq = logits[b, : int(lens[b])].argmax(-1)
        keep = np.ones_like(seq, dtype=bool)
        keep[1:] = seq[1:] != seq[:-1]
        seq = seq[keep]
        out.append(seq[seq != BLANK].tolist())
    return out


def load_speech(path: str, seconds: float) -> np.ndarray:
    """Real mono 16 kHz audio from a file, trimmed to the first `seconds`."""
    from quan_transcribe.audio import load_audio, to_16k_mono

    wav = to_16k_mono(load_audio(path), 16000)
    return wav[: int(seconds * SR)].astype(np.float32)


def wer(ref: list[str], hyp: list[str]) -> float:
    """Word error rate: Levenshtein over words divided by reference length."""
    d = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        d[i][0] = i
    for j in range(len(hyp) + 1):
        d[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            d[i][j] = min(
                d[i - 1][j] + 1,
                d[i][j - 1] + 1,
                d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]),
            )
    return d[len(ref)][len(hyp)] / max(1, len(ref))


def main():
    import onnxruntime as ort

    asr = QuanTranscribe.from_pretrained(MODEL, device="cpu")
    model = asr.model.float().eval()
    sess = ort.InferenceSession(GRAPH, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(0)
    a = rng.standard_normal(2 * SR).astype(np.float32) * 0.1
    b = rng.standard_normal(3 * SR).astype(np.float32) * 0.1

    def torch_run(wav, lens):
        w = torch.from_numpy(wav).unsqueeze(0)
        ln = torch.tensor([lens], dtype=torch.int64)
        with torch.no_grad():
            logits, ll = model(w, ln, streaming=False, left_chunks=None)
        return logits.numpy(), ll.numpy()

    def onnx_run(wav, lens):
        w = wav.reshape(1, -1)
        ln = np.array([lens], dtype=np.int64)
        logits, ll = sess.run(None, {"wav": w, "wav_lens": ln})
        return logits, ll

    def compare(name, t_log, t_len, o_log, o_len):
        t_log, o_log = t_log[0, : t_len[0]], o_log[0, : o_len[0]]
        diff = float(np.abs(t_log - o_log).max())
        agree = float((t_log.argmax(-1) == o_log.argmax(-1)).mean())
        span = float(t_log.max() - t_log.min())
        rel = diff / span if span > 0 else 0.0
        ok = agree == 1.0 and rel < 0.1
        print(
            f"{'PASS' if ok else 'FAIL'} {name}: max|diff|={diff:.2e} rel={rel:.4f} "
            f"span={span:.2e} argmax_agree={agree:.4f}"
        )
        return ok

    results = []

    # 1. single(A): torch vs ONNX.
    t = torch_run(a, len(a))
    o = onnx_run(a, len(a))
    results.append(compare("single(A)", t[0], t[1], o[0], o[1]))

    # 2. batch([A, B_padded])[0] == single(A), on logits and CTC argmax.
    max_len = max(len(a), len(b))
    batch = np.zeros((2, max_len), dtype=np.float32)
    batch[0, : len(a)] = a
    batch[1, : len(b)] = b
    lens = np.array([len(a), len(b)], dtype=np.int64)
    with torch.no_grad():
        t_batch, t_bl = model(
            torch.from_numpy(batch),
            torch.from_numpy(lens),
            streaming=False,
            left_chunks=None,
        )
    t_batch, t_bl = t_batch.numpy(), t_bl.numpy()
    o_batch, o_bl = sess.run(None, {"wav": batch, "wav_lens": lens})

    # torch batch item 0 vs torch single(A), over single(A)'s valid frames
    n0 = int(t[1][0])
    d_t = float(np.abs(t_batch[0, :n0] - t[0][:n0]).max())
    agree_t = float((t_batch[0, :n0].argmax(-1) == t[0][:n0].argmax(-1)).mean())
    ok_t = d_t < 1e-4 and agree_t == 1.0
    print(
        f"{'PASS' if ok_t else 'FAIL'} batch[0]==single(A) torch: max|diff|={d_t:.2e} argmax_agree={agree_t:.4f}"
    )
    results.append(ok_t)

    # ONNX batch item 0 vs ONNX single(A)
    o0 = int(o[1][0])
    d_o = float(np.abs(o_batch[0, :o0] - o[0][:o0]).max())
    agree_o = float((o_batch[0, :o0].argmax(-1) == o[0][:o0].argmax(-1)).mean())
    ok_o = d_o < 1e-4 and agree_o == 1.0
    print(
        f"{'PASS' if ok_o else 'FAIL'} batch[0]==single(A) onnx: max|diff|={d_o:.2e} argmax_agree={agree_o:.4f}"
    )
    results.append(ok_o)

    # 3. pad leak: extra padding on B, A's logits unchanged (torch and ONNX).
    batch2 = np.zeros((2, max_len + 5000), dtype=np.float32)
    batch2[0, : len(a)] = a
    batch2[1, : len(b)] = b
    lens2 = np.array([len(a), len(b)], dtype=np.int64)
    with torch.no_grad():
        t2, t2l = model(
            torch.from_numpy(batch2),
            torch.from_numpy(lens2),
            streaming=False,
            left_chunks=None,
        )
    t2, t2l = t2.numpy(), t2l.numpy()
    o2, o2l = sess.run(None, {"wav": batch2, "wav_lens": lens2})

    leak_t = float(np.abs(t_batch[0, :n0] - t2[0][:n0]).max())
    leak_o = float(np.abs(o_batch[0, :o0] - o2[0][:o0]).max())
    ok_leak = leak_t < 1e-4 and leak_o < 1e-4
    print(
        f"{'PASS' if ok_leak else 'FAIL'} pad-leak: torch shift={leak_t:.2e} onnx shift={leak_o:.2e}"
    )
    results.append(ok_leak)

    # 4. logit_lens correctness: ONNX == torch exactly, and stable for A.
    lens_ok = (
        np.array_equal(o[1], t[1])
        and np.array_equal(o_bl, t_bl)
        and np.array_equal(o2l, t2l)
        and o_bl[0] == o[1][0]
        and o2l[0] == o[1][0]
        and int(o[1][0]) > 0
    )
    print(
        f"{'PASS' if lens_ok else 'FAIL'} logit_lens: single={int(t[1][0])} batch={int(t_bl[0])} padded={int(t2l[0])}"
    )
    results.append(lens_ok)

    # 5. window experiment on real Vietnamese speech: full vs 10 vs 15 chunks.
    # Reference is the full-audio transcript; WER and logit divergence of each
    # window against it decide the window size on real data, not noise.
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    speech = load_speech(os.path.join(repo, "samples", "sales-call-72s.mp3"), 72.0)
    full_log, full_len = onnx_run(speech, len(speech))
    full_tr = greedy(full_log, full_len)[0]
    full_text = asr.decode_units(full_tr)
    print(f"full audio: {len(full_tr)} tok, text={full_text!r}")
    for w_chunks in (10, 15):
        n = w_chunks * CHUNK
        win = speech[-n:]
        win_log, win_len = onnx_run(win, len(win))
        win_tr = greedy(win_log, win_len)[0]
        win_text = asr.decode_units(win_tr)
        # newest chunk = last 12 encoder frames of each
        tail_full = full_log[0, -12:].argmax(-1)
        tail_win = win_log[0, -12:].argmax(-1)
        agree = float((tail_full == tail_win).mean())
        # logit divergence on the overlapping newest chunk
        span = float(full_log[0, -12:].max() - full_log[0, -12:].min())
        ldiff = float(np.abs(full_log[0, -12:] - win_log[0, -12:]).max())
        rel = ldiff / span if span > 0 else 0.0
        print(
            f"window {w_chunks} chunks: last-chunk argmax agree={agree:.4f} logit rel={rel:.4f} "
            f"WER(vs full)={wer(full_tr, win_tr):.4f} text={win_text!r}"
        )

    print(f"\n{sum(results)}/{len(results)} parity checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
