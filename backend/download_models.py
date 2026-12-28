"""Reliable, stdlib-only downloader for local ONNX embedding and reranker models.

Usage:
    python -m backend.download_models            # download missing model files
    python -m backend.download_models --check    # verify local files without downloading
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable

from backend.config import EMBEDDING_MODEL_DIR, RERANKER_MODEL_DIR


DEFAULT_EMBEDDING_REPO = os.getenv(
    "RIA_EMBEDDING_MODEL_REPO",
    "sentence-transformers/all-MiniLM-L6-v2",
)
DEFAULT_RERANKER_REPO = os.getenv(
    "RIA_RERANKER_MODEL_REPO",
    "temsa/ms-marco-MiniLM-L-6-v2-onnx-cpu-qint8",
)

MODEL_SPECS: tuple[dict[str, object], ...] = (
    {
        "name": "embedding",
        "repo": DEFAULT_EMBEDDING_REPO,
        "target_dir": EMBEDDING_MODEL_DIR,
        # (local relative path, tuple of candidate remote paths in repo)
        "files": (
            ("model.onnx", ("onnx/model.onnx", "model.onnx")),
            ("config.json", ("config.json",)),
            ("special_tokens_map.json", ("special_tokens_map.json",)),
            ("tokenizer.json", ("tokenizer.json",)),
            ("tokenizer_config.json", ("tokenizer_config.json",)),
            ("vocab.txt", ("vocab.txt",)),
        ),
    },
    {
        "name": "reranker",
        "repo": DEFAULT_RERANKER_REPO,
        "target_dir": RERANKER_MODEL_DIR,
        "files": (
            ("onnx/model.onnx", ("onnx/model.onnx",)),
            ("config.json", ("config.json",)),
            ("special_tokens_map.json", ("special_tokens_map.json",)),
            ("tokenizer.json", ("tokenizer.json",)),
            ("tokenizer_config.json", ("tokenizer_config.json",)),
            ("vocab.txt", ("vocab.txt",)),
        ),
    },
)

CHUNK_SIZE = 1024 * 256
DOWNLOAD_TIMEOUT_SECONDS = 120


def _hf_resolve_url(repo: str, remote_path: str, revision: str = "main") -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{remote_path}"


def _download_atomic(url: str, destination: Path, timeout: float = DOWNLOAD_TIMEOUT_SECONDS) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "research-intelligence-assistant/1.0"},
    )
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    total_bytes = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            if status < 200 or status >= 300:
                raise RuntimeError(f"HTTP {status} for {url}")
            with tmp_path.open("wb") as output:
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    output.write(chunk)
                    total_bytes += len(chunk)
                output.flush()
                os.fsync(output.fileno())
        if total_bytes == 0:
            raise RuntimeError(f"Downloaded empty file from {url}")
        os.replace(tmp_path, destination)
        return total_bytes
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def verify_models(specs: Iterable[dict[str, object]] = MODEL_SPECS) -> list[tuple[str, Path]]:
    """Return list of (model_name, missing_path) entries for missing/empty files."""
    missing: list[tuple[str, Path]] = []
    for spec in specs:
        name = str(spec["name"])
        target_dir = Path(spec["target_dir"])  # type: ignore[arg-type]
        for local_rel, _ in spec["files"]:  # type: ignore[attr-defined]
            path = target_dir / local_rel
            if not path.is_file() or path.stat().st_size == 0:
                missing.append((name, path))
    return missing


def download_models(
    specs: Iterable[dict[str, object]] = MODEL_SPECS,
    *,
    force: bool = False,
    downloader=_download_atomic,
) -> dict[str, int]:
    """Download missing model assets (or all assets when force=True)."""
    counts = {"downloaded": 0, "skipped": 0}
    for spec in specs:
        name = str(spec["name"])
        repo = str(spec["repo"])
        target_dir = Path(spec["target_dir"])  # type: ignore[arg-type]
        for local_rel, remote_candidates in spec["files"]:  # type: ignore[attr-defined]
            destination = target_dir / local_rel
            if not force and destination.is_file() and destination.stat().st_size > 0:
                counts["skipped"] += 1
                continue

            last_error: Exception | None = None
            for remote_path in remote_candidates:
                url = _hf_resolve_url(repo, remote_path)
                try:
                    size = downloader(url, destination)
                    print(f"[{name}] downloaded {local_rel} ({size} bytes)")
                    counts["downloaded"] += 1
                    last_error = None
                    break
                except (urllib.error.URLError, OSError, RuntimeError) as exc:
                    last_error = exc
            if last_error is not None:
                raise RuntimeError(
                    f"Failed to download {name} file '{local_rel}' from {repo}: {last_error}"
                ) from last_error
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify or download local ONNX models.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify required model files exist locally without downloading.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if already present locally.",
    )
    args = parser.parse_args(argv)

    if args.check:
        missing = verify_models()
        if missing:
            for name, path in missing:
                print(f"MISSING [{name}]: {path}", file=sys.stderr)
            return 1
        print("All required ONNX model files are present.")
        return 0

    counts = download_models(force=args.force)
    print(
        f"Model sync complete: downloaded={counts['downloaded']} skipped={counts['skipped']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
