#!/usr/bin/env python3
"""Auto-export entrypoint for the QUAN-ASR Server auto Docker images.

When --model-path / --model (or MODEL / MODEL_PATH env) points to a PyTorch or
safetensors checkpoint in the QuanCTC / EmbeddingGemma-2 family without an
existing .onnx graph, this script exports it once into ONNX_CACHE_DIR (never
writing into the read-only model mount) and then execs the Go server binary
with --model-path pointed at the cached ONNX directory.

When the model already ships .onnx, or when the model is not a supported
checkpoint layout, the Go server is exec'd immediately and unchanged.
"""

from __future__ import annotations

import fcntl
import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping

DEFAULT_SERVER_BIN = "/usr/local/bin/server"
DEFAULT_CACHE_DIR = "/cache/onnx"
DEFAULT_EXPORT_SCRIPT = "/app/scripts/export_onnx.py"
READY_MARKER = ".ready"

ExportFn = Callable[[str, str, str], None]


def parse_model_args(argv: list[str], env: Mapping[str, str]) -> tuple[str, bool]:
    """Return (model_ref, has_served_model_name)."""
    model_ref = ""
    has_served_name = bool(env.get("SERVED_MODEL_NAME") or env.get("MODEL_NAME"))
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("--model-path", "--model"):
            if i + 1 < len(argv):
                model_ref = argv[i + 1]
                i += 2
                continue
        elif arg.startswith("--model-path=") or arg.startswith("--model="):
            model_ref = arg.split("=", 1)[1]
        elif arg == "--served-model-name" or arg.startswith("--served-model-name="):
            has_served_name = True
            if arg == "--served-model-name" and i + 1 < len(argv):
                i += 2
                continue
        i += 1
    if not model_ref:
        model_ref = (
            env.get("MODEL") or env.get("MODEL_PATH") or env.get("QUAN_MODEL") or ""
        )
    return model_ref, has_served_name


def target_quant(env: Mapping[str, str]) -> str:
    """Resolve the ONNX precision to export.

    FP32 is used for GPU and explicit fp16/fp32 requests to avoid the -1e9
    attention-mask overflow in Gemma4 audio towers; Go's resolveGraph loads
    model_fp32.onnx automatically when no fp16 graph exists.
    """
    q = (env.get("ONNX_QUANT") or "").strip().lower()
    if q == "int8":
        return "int8"
    if q in ("fp32", "fp16", "int16"):
        return "fp32"
    provider = (env.get("ONNX_PROVIDER") or "").strip().lower()
    device = (env.get("DEVICE") or "").strip().lower()
    if provider in ("cuda", "tensorrt") or device in ("cuda", "gpu", "tensorrt"):
        return "fp32"
    return "int8"


def has_onnx(path: str) -> bool:
    if not path or not os.path.exists(path):
        return False
    if os.path.isfile(path):
        return path.lower().endswith(".onnx")
    return any(
        os.path.isfile(os.path.join(path, name)) and name.lower().endswith(".onnx")
        for name in os.listdir(path)
    )


def has_pytorch_checkpoint(path: str) -> bool:
    if not path or not os.path.isdir(path):
        return False
    safetensors_ok = (
        os.path.isfile(os.path.join(path, "config.json"))
        and os.path.isfile(os.path.join(path, "units.json"))
        and os.path.isfile(os.path.join(path, "model.safetensors"))
    )
    if safetensors_ok:
        return True
    return bool(glob.glob(os.path.join(path, "*.pt")))


def is_repo_id(ref: str) -> bool:
    if not ref or ref.startswith(("/", "./", "../", "~")):
        return False
    if os.path.exists(ref):
        return False
    return "/" in ref


def _split_rev(ref: str) -> tuple[str, str]:
    if "@" in ref:
        repo, rev = ref.split("@", 1)
        return repo, rev or "main"
    return ref, "main"


def _safe_name(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip()).strip("-")
    return cleaned or "model"


def _name_from_ref(ref: str) -> str:
    repo, _ = _split_rev(ref)
    clean = repo.replace("\\", "/").rstrip("/")
    return clean.rsplit("/", 1)[-1] if "/" in clean else clean


def _local_fingerprint(path: str, quant: str) -> str:
    h = hashlib.sha256()
    h.update(quant.encode("utf-8"))
    candidates = ["config.json", "units.json", "model.safetensors"]
    for pt in sorted(glob.glob(os.path.join(path, "*.pt"))):
        candidates.append(os.path.basename(pt))
    seen: set[str] = set()
    for name in sorted(candidates):
        if name in seen:
            continue
        seen.add(name)
        fp = os.path.join(path, name)
        if not os.path.isfile(fp):
            continue
        st = os.stat(fp)
        h.update(f"\0{name}\0{st.st_size}\0{st.st_mtime_ns}".encode())
    base = _safe_name(os.path.basename(os.path.abspath(path).rstrip(os.sep)))
    return f"{base}-{h.hexdigest()[:12]}-{quant}"


def _hub_info(ref: str, env: Mapping[str, str]) -> tuple[bool, str | None]:
    """Inspect a Hugging Face repo. Returns (needs_export, cache_key)."""
    from huggingface_hub import HfApi

    repo, rev = _split_rev(ref)
    token = env.get("HF_TOKEN") or None
    info = HfApi(token=token).model_info(repo, revision=rev)
    names = {
        s.rfilename for s in (info.siblings or []) if getattr(s, "rfilename", None)
    }
    if any(n.lower().endswith(".onnx") for n in names):
        return False, None
    has_sf = {"config.json", "units.json", "model.safetensors"}.issubset(names)
    has_pt = any(n.endswith(".pt") and "/" not in n for n in names)
    if not (has_sf or has_pt):
        return False, None
    sha = getattr(info, "sha", None) or rev
    digest = hashlib.sha256(f"{repo}@{sha}".encode()).hexdigest()[:12]
    return True, f"{_safe_name(repo)}-{digest}"


def is_cache_ready(target_dir: str) -> bool:
    if not os.path.isdir(target_dir):
        return False
    if not os.path.isfile(os.path.join(target_dir, READY_MARKER)):
        return False
    if not os.path.isfile(os.path.join(target_dir, "vocab.json")):
        return False
    return has_onnx(target_dir)


def _default_export(model_ref: str, stage_dir: str, quant: str) -> None:
    cmd = [
        sys.executable,
        DEFAULT_EXPORT_SCRIPT,
        "--model",
        model_ref,
        "--out-dir",
        stage_dir,
        "--quant",
        quant,
    ]
    print(f"[auto-export] running: {' '.join(cmd)}", file=sys.stderr, flush=True)
    subprocess.run(cmd, check=True)


def _export_into_cache(
    model_ref: str,
    cache_root: str,
    cache_key: str,
    quant: str,
    export_fn: ExportFn,
) -> str:
    os.makedirs(cache_root, exist_ok=True)
    target_dir = os.path.join(cache_root, cache_key)
    lock_path = os.path.join(cache_root, f"{cache_key}.lock")
    with open(lock_path, "w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if is_cache_ready(target_dir):
            print(f"[auto-export] cache hit: {target_dir}", file=sys.stderr, flush=True)
            return target_dir
        stage_dir = f"{target_dir}.tmp"
        if os.path.exists(stage_dir):
            shutil.rmtree(stage_dir)
        os.makedirs(stage_dir, exist_ok=True)
        try:
            export_fn(model_ref, stage_dir, quant)
            with open(
                os.path.join(stage_dir, READY_MARKER), "w", encoding="utf-8"
            ) as f:
                f.write("ok\n")
            if os.path.exists(target_dir):
                shutil.rmtree(target_dir)
            os.replace(stage_dir, target_dir)
        except Exception:
            if os.path.exists(stage_dir):
                shutil.rmtree(stage_dir, ignore_errors=True)
            raise
    return target_dir


def ensure_onnx(
    model_ref: str,
    cache_root: str,
    quant: str,
    env: Mapping[str, str] | None = None,
    export_fn: ExportFn | None = None,
) -> str:
    """Return the local ONNX dir if exported, or model_ref unchanged."""
    env = env if env is not None else os.environ
    export_fn = export_fn if export_fn is not None else _default_export

    if not model_ref or has_onnx(model_ref):
        return model_ref

    if has_pytorch_checkpoint(model_ref):
        key = _local_fingerprint(model_ref, quant)
        return _export_into_cache(model_ref, cache_root, key, quant, export_fn)

    auto_hub = (env.get("AUTO_EXPORT_HUB") or "true").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    if auto_hub and is_repo_id(model_ref):
        try:
            needs_export, key_base = _hub_info(model_ref, env)
        except Exception as exc:
            print(
                f"[auto-export] Hub inspection skipped for {model_ref}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return model_ref
        if needs_export and key_base:
            return _export_into_cache(
                model_ref, cache_root, f"{key_base}-{quant}", quant, export_fn
            )

    return model_ref


def rewrite_args(
    argv: list[str],
    resolved_dir: str,
    original_ref: str,
    env: Mapping[str, str],
) -> list[str]:
    """Rewrite argv to point at resolved_dir while preserving served model name."""
    out: list[str] = []
    replaced = False
    has_served_name = bool(env.get("SERVED_MODEL_NAME") or env.get("MODEL_NAME"))
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("--model-path", "--model"):
            out.append(arg)
            if i + 1 < len(argv):
                out.append(resolved_dir)
                replaced = True
                i += 2
                continue
        elif arg.startswith("--model-path="):
            out.append(f"--model-path={resolved_dir}")
            replaced = True
        elif arg.startswith("--model="):
            out.append(f"--model={resolved_dir}")
            replaced = True
        else:
            if arg == "--served-model-name" or arg.startswith("--served-model-name="):
                has_served_name = True
            out.append(arg)
            if arg == "--served-model-name" and i + 1 < len(argv):
                out.append(argv[i + 1])
                i += 2
                continue
        i += 1
    if not replaced:
        out.extend(["--model-path", resolved_dir])
    if not has_served_name and original_ref:
        name = _name_from_ref(original_ref)
        if name:
            out.extend(["--served-model-name", name])
    return out


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    env = os.environ
    model_ref, _ = parse_model_args(args, env)
    cache_root = env.get("ONNX_CACHE_DIR") or DEFAULT_CACHE_DIR
    quant = target_quant(env)

    resolved = ensure_onnx(model_ref, cache_root, quant, env=env)
    final_args = (
        rewrite_args(args, resolved, model_ref, env) if resolved != model_ref else args
    )
    server_bin = env.get("SERVER_BIN") or DEFAULT_SERVER_BIN
    os.execv(server_bin, [server_bin, *final_args])


if __name__ == "__main__":
    main()
