"""
Check whether local/remote are using the exact same model revision/files.

Run on each machine separately, then compare outputs:

  python -m local.check_model_fingerprint --model Qwen/Qwen2-7B-Instruct
  python -m local.check_model_fingerprint --model /path/to/local/model_dir

Recommended: run for both base model and EA model path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download


DEFAULT_KEY_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "model.safetensors",
    "pytorch_model.bin",
]


def _is_repo_id(s: str) -> bool:
    # Good enough heuristic: "org/name" or "name".
    p = Path(s)
    return not p.exists()


def _partial_sha256(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    size = path.stat().st_size
    h = hashlib.sha256()
    with path.open("rb") as f:
        head = f.read(chunk_bytes)
        h.update(head)
        if size > chunk_bytes:
            f.seek(max(0, size - chunk_bytes))
            tail = f.read(chunk_bytes)
            h.update(tail)
    h.update(str(size).encode("utf-8"))
    return h.hexdigest()


def _full_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _fingerprint_dir(model_dir: Path, key_files: list[str], full_hash: bool) -> dict[str, Any]:
    files: dict[str, Any] = {}
    for rel in key_files:
        p = model_dir / rel
        if not p.is_file():
            continue
        files[rel] = {
            "size": p.stat().st_size,
            "sha256": _full_sha256(p) if full_hash else _partial_sha256(p),
            "hash_mode": "full" if full_hash else "partial_head_tail_plus_size",
        }
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description="Fingerprint model revision/files for local-vs-remote comparison")
    ap.add_argument("--model", required=True, help="HF repo id or local model directory")
    ap.add_argument("--revision", default=None, help="HF revision/tag/commit for repo ids")
    ap.add_argument(
        "--key-files",
        nargs="*",
        default=DEFAULT_KEY_FILES,
        help="Files to hash relative to model dir",
    )
    ap.add_argument(
        "--full-hash",
        action="store_true",
        help="Use full-file SHA256 (slower, strongest). Default uses partial hash.",
    )
    args = ap.parse_args()

    out: dict[str, Any] = {
        "input_model": args.model,
        "input_revision": args.revision,
    }

    if _is_repo_id(args.model):
        api = HfApi()
        info = api.model_info(args.model, revision=args.revision)
        local_snapshot = Path(
            snapshot_download(repo_id=args.model, revision=args.revision, allow_patterns=args.key_files)
        )
        # snapshot path usually ends with .../snapshots/<commit_hash>
        resolved_commit = local_snapshot.name if local_snapshot.parent.name == "snapshots" else None
        out.update(
            {
                "source_type": "hf_repo_id",
                "repo_id": args.model,
                "resolved_revision_from_api": info.sha,
                "snapshot_path": str(local_snapshot),
                "resolved_revision_from_snapshot_path": resolved_commit,
            }
        )
        out["files"] = _fingerprint_dir(local_snapshot, args.key_files, args.full_hash)
    else:
        model_dir = Path(args.model).expanduser().resolve()
        if not model_dir.is_dir():
            raise SystemExit(f"Model directory not found: {model_dir}")
        out.update(
            {
                "source_type": "local_path",
                "model_dir": str(model_dir),
            }
        )
        out["files"] = _fingerprint_dir(model_dir, args.key_files, args.full_hash)

    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

