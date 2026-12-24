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
