"""Runtime configuration for backend paths and local integrations."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(
    os.getenv("RIA_PROJECT_ROOT", Path(__file__).resolve().parents[1])
).expanduser().resolve()

DATA_DIR = Path(os.getenv("RIA_DATA_DIR", PROJECT_ROOT / "data")).expanduser().resolve()
UPLOAD_ROOT = Path(os.getenv("RIA_UPLOAD_DIR", DATA_DIR / "uploads")).expanduser().resolve()
EMBEDDING_ROOT = Path(
    os.getenv("RIA_EMBEDDING_DIR", DATA_DIR / "embeddings")
).expanduser().resolve()
DATABASE_PATH = Path(
    os.getenv("RIA_DATABASE_PATH", DATA_DIR / "research.db")
).expanduser().resolve()

EMBEDDING_MODEL_DIR = Path(
    os.getenv(
        "RIA_EMBEDDING_MODEL_DIR",
        PROJECT_ROOT / "models" / "all-MiniLM-L6-v2",
    )
).expanduser().resolve()
RERANKER_MODEL_DIR = Path(
    os.getenv(
        "RIA_RERANKER_MODEL_DIR",
        PROJECT_ROOT / "models" / "ms-marco-MiniLM-L6-v2",
    )
).expanduser().resolve()

OLLAMA_BASE_URL = os.getenv("RIA_OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("RIA_OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_TIMEOUT = float(os.getenv("RIA_OLLAMA_TIMEOUT", "120"))


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    value = int(raw.strip())
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _env_list(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


# Local low-memory ONNX Runtime defaults (targeted at ~512 MB environments).
ONNX_INTRA_OP_THREADS = _env_int("RIA_ONNX_INTRA_OP_THREADS", 1)
ONNX_INTER_OP_THREADS = _env_int("RIA_ONNX_INTER_OP_THREADS", 1)
ONNX_ENABLE_MEM_ARENA = _env_bool("RIA_ONNX_ENABLE_MEM_ARENA", False)
ONNX_ENABLE_MEM_PATTERN = _env_bool("RIA_ONNX_ENABLE_MEM_PATTERN", False)

# Inference & retrieval defaults.
EMBEDDING_BATCH_SIZE = _env_int("RIA_EMBEDDING_BATCH_SIZE", 4)
RERANKER_BATCH_SIZE = _env_int("RIA_RERANKER_BATCH_SIZE", 1)
DEFAULT_CANDIDATE_K = _env_int("RIA_DEFAULT_CANDIDATE_K", 20)

# Upload & server reliability limits.
MAX_UPLOAD_MB = _env_int("RIA_MAX_UPLOAD_MB", 15)
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_CONCURRENT_UPLOADS = _env_int("RIA_MAX_CONCURRENT_UPLOADS", 1)

# Security configuration.
CORS_ORIGINS = _env_list(
    "RIA_CORS_ORIGINS",
    ["http://localhost:5173", "http://127.0.0.1:5173"],
)
ADMIN_TOKEN = os.getenv("RIA_ADMIN_TOKEN", "").strip()

# Practical sliding-window rate limits (requests per window).
RATE_LIMIT_ENABLED = _env_bool("RIA_RATE_LIMIT_ENABLED", True)
RATE_LIMIT_WINDOW_SECONDS = _env_int("RIA_RATE_LIMIT_WINDOW_SECONDS", 60)
RATE_LIMIT_UPLOAD = _env_int("RIA_RATE_LIMIT_UPLOAD", 10)
RATE_LIMIT_ANSWER = _env_int("RIA_RATE_LIMIT_ANSWER", 30)
RATE_LIMIT_SEARCH = _env_int("RIA_RATE_LIMIT_SEARCH", 60)
RATE_LIMIT_COMPARE = _env_int("RIA_RATE_LIMIT_COMPARE", 30)
RATE_LIMIT_PAPER_COMPARISON = _env_int("RIA_RATE_LIMIT_PAPER_COMPARISON", 15)

# Multi-paper research comparison settings (single source of truth).
MIN_COMPARISON_PAPERS = 2
MAX_COMPARISON_PAPERS = _env_int("RIA_MAX_COMPARISON_PAPERS", 5, minimum=2)
COMPARISON_MAX_CHARS_PER_PAPER = _env_int("RIA_COMPARISON_MAX_CHARS_PER_PAPER", 4500, minimum=500)
COMPARISON_MAX_TOTAL_CONTEXT_CHARS = _env_int("RIA_COMPARISON_MAX_TOTAL_CONTEXT_CHARS", 18000, minimum=2000)
COMPARISON_CHUNKS_PER_DIMENSION = _env_int("RIA_COMPARISON_CHUNKS_PER_DIMENSION", 2, minimum=1)
