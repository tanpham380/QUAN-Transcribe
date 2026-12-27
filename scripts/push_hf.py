"""Push the ONNX graph, vocab and model card to a Hugging Face model repo.

Creates the repo if it does not exist, then uploads README.hf.md as README.md,
vocab.json and the .onnx graph. Needs HF_TOKEN in the environment.

Usage:
    python scripts/push_hf.py --repo tanpham380/viegem-asr-onnx \
        --onnx viegem_asr_fp32.onnx --vocab vocab.json --readme README.hf.md
"""

import argparse
import os

from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--readme", required=True)
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN not set")

    api = HfApi(token=token)
    api.create_repo(args.repo, repo_type="model", exist_ok=True)
    api.upload_file(
        path_or_fileobj=args.readme,
        path_in_repo="README.md",
        repo_id=args.repo,
        repo_type="model",
    )
    api.upload_file(
        path_or_fileobj=args.vocab,
        path_in_repo="vocab.json",
        repo_id=args.repo,
        repo_type="model",
    )
    api.upload_file(
        path_or_fileobj=args.onnx,
        path_in_repo=os.path.basename(args.onnx),
        repo_id=args.repo,
        repo_type="model",
    )
    print(f"pushed {args.repo}")


if __name__ == "__main__":
    main()
