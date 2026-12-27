"""Unit tests for scripts/entrypoint_auto.py (stdlib only, no PyTorch/network)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import entrypoint_auto as ea


def _write(path: str, content: bytes = b"x") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(content)


def _fake_export(_model_ref: str, stage_dir: str, quant: str) -> None:
    _write(os.path.join(stage_dir, f"model_{quant}.onnx"), b"onnx-graph")
    _write(os.path.join(stage_dir, "vocab.json"), b'["", "", "a"]')
    _write(os.path.join(stage_dir, "config.json"), b'{"model_type": "quan-ctc"}')


class EntrypointAutoTest(unittest.TestCase):
    def test_onnx_dir_bypasses_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = os.path.join(tmp, "onnx-model")
            cache_dir = os.path.join(tmp, "cache")
            _write(os.path.join(model_dir, "model.onnx"), b"g")
            _write(os.path.join(model_dir, "vocab.json"), b"[]")
            calls = []

            def spy(ref: str, stage: str, q: str) -> None:
                calls.append((ref, stage, q))

            got = ea.ensure_onnx(model_dir, cache_dir, "fp32", env={}, export_fn=spy)
            self.assertEqual(got, model_dir)
            self.assertEqual(calls, [])

    def test_safetensors_export_cache_hit_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = os.path.join(tmp, "QUAN-Transcribe-1.0")
            cache_dir = os.path.join(tmp, "cache")
            _write(os.path.join(model_dir, "config.json"), b"{}")
            _write(os.path.join(model_dir, "units.json"), b'{"gemma_ids": [1]}')
            _write(os.path.join(model_dir, "model.safetensors"), b"weights-v1")
            calls = []

            def exporter(ref: str, stage: str, q: str) -> None:
                calls.append((ref, q))
                _fake_export(ref, stage, q)

            out1 = ea.ensure_onnx(
                model_dir, cache_dir, "fp32", env={}, export_fn=exporter
            )
            self.assertTrue(ea.is_cache_ready(out1))
            self.assertEqual(len(calls), 1)

            # Second boot hits cache and does not re-export.
            out2 = ea.ensure_onnx(
                model_dir, cache_dir, "fp32", env={}, export_fn=exporter
            )
            self.assertEqual(out2, out1)
            self.assertEqual(len(calls), 1)

            # Changing checkpoint size invalidates cache key and re-exports.
            _write(os.path.join(model_dir, "model.safetensors"), b"weights-v2-longer")
            out3 = ea.ensure_onnx(
                model_dir, cache_dir, "fp32", env={}, export_fn=exporter
            )
            self.assertNotEqual(out3, out1)
            self.assertTrue(ea.is_cache_ready(out3))
            self.assertEqual(len(calls), 2)

    def test_pt_checkpoint_triggers_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = os.path.join(tmp, "VieGem-ASR")
            cache_dir = os.path.join(tmp, "cache")
            _write(os.path.join(model_dir, "viegem_asr.pt"), b"pt")
            calls = []

            def exporter(ref: str, stage: str, q: str) -> None:
                calls.append(ref)
                _fake_export(ref, stage, q)

            out = ea.ensure_onnx(
                model_dir, cache_dir, "int8", env={}, export_fn=exporter
            )
            self.assertTrue(os.path.isfile(os.path.join(out, "model_int8.onnx")))
            self.assertEqual(calls, [model_dir])

    def test_failed_export_cleans_staging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = os.path.join(tmp, "QUAN-Transcribe-1.0")
            cache_dir = os.path.join(tmp, "cache")
            _write(os.path.join(model_dir, "config.json"), b"{}")
            _write(os.path.join(model_dir, "units.json"), b'{"gemma_ids": [1]}')
            _write(os.path.join(model_dir, "model.safetensors"), b"w")

            def failing(_ref: str, stage: str, _q: str) -> None:
                _write(os.path.join(stage, "partial.onnx"), b"bad")
                raise RuntimeError("boom")

            with self.assertRaises(RuntimeError):
                ea.ensure_onnx(model_dir, cache_dir, "fp32", env={}, export_fn=failing)

            entries = os.listdir(cache_dir)
            self.assertFalse(
                any(e.endswith(".tmp") for e in entries), f"leftover tmp: {entries}"
            )
            self.assertFalse(
                any(
                    os.path.isfile(os.path.join(cache_dir, e, ea.READY_MARKER))
                    for e in entries
                )
            )

    def test_rewrite_args_forms_and_served_name(self) -> None:
        # Space-separated --model-path, no --served-model-name -> injects original basename.
        got = ea.rewrite_args(
            ["--model-path", "/mnt/QUAN-Transcribe-1.0", "--port", "8000"],
            "/cache/onnx/abc",
            "/mnt/QUAN-Transcribe-1.0",
            {},
        )
        self.assertEqual(
            got,
            [
                "--model-path",
                "/cache/onnx/abc",
                "--port",
                "8000",
                "--served-model-name",
                "QUAN-Transcribe-1.0",
            ],
        )

        # Equals form with explicit --served-model-name -> preserves explicit name.
        got2 = ea.rewrite_args(
            ["--model-path=/mnt/QUAN-Transcribe-1.0", "--served-model-name", "my-asr"],
            "/cache/onnx/abc",
            "/mnt/QUAN-Transcribe-1.0",
            {},
        )
        self.assertEqual(
            got2, ["--model-path=/cache/onnx/abc", "--served-model-name", "my-asr"]
        )

        # Model provided via env -> appends --model-path and --served-model-name.
        got3 = ea.rewrite_args(
            ["--port", "8000"],
            "/cache/onnx/abc",
            "qnguyen3/QUAN-Transcribe-1.0",
            {},
        )
        self.assertEqual(
            got3,
            [
                "--port",
                "8000",
                "--model-path",
                "/cache/onnx/abc",
                "--served-model-name",
                "QUAN-Transcribe-1.0",
            ],
        )

    def test_target_quant(self) -> None:
        self.assertEqual(
            ea.target_quant({"ONNX_QUANT": "auto", "DEVICE": "cpu"}), "int8"
        )
        self.assertEqual(
            ea.target_quant({"ONNX_QUANT": "auto", "ONNX_PROVIDER": "cuda"}), "fp32"
        )
        self.assertEqual(
            ea.target_quant({"ONNX_QUANT": "auto", "DEVICE": "gpu"}), "fp32"
        )
        self.assertEqual(
            ea.target_quant({"ONNX_QUANT": "int8", "ONNX_PROVIDER": "cuda"}), "int8"
        )
        self.assertEqual(
            ea.target_quant({"ONNX_QUANT": "fp16", "DEVICE": "cpu"}), "fp32"
        )
        self.assertEqual(ea.target_quant({}), "int8")


if __name__ == "__main__":
    unittest.main()
