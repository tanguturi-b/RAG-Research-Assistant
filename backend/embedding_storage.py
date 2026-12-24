"""Persistent per-document NumPy embedding storage."""

from __future__ import annotations

import json
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from backend.database import DATABASE_PATH
from backend.config import EMBEDDING_ROOT
from backend.document_manager import get_chunks_for_document


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EMBEDDING_ROOT = EMBEDDING_ROOT
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DIMENSION = 384
FORMAT_VERSION = 1


class EmbeddingStorageError(RuntimeError):
    """Raised when persistent embedding data is missing or invalid."""


def _validate_document_id(document_id: str) -> None:
    if not isinstance(document_id, str) or not document_id:
        raise ValueError("document_id must be a non-empty string.")
    if document_id in (".", "..") or "/" in document_id or "\\" in document_id:
        raise ValueError("document_id must not contain path separators.")


def _embedding_paths(
    embedding_root: str | Path,
    document_id: str,
) -> tuple[Path, Path]:
    root = Path(embedding_root)
    return root / f"{document_id}.npy", root / f"{document_id}.json"


def _atomic_replace_bytes(destination: Path, writer) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        with temporary_path.open("wb") as output:
            writer(output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _atomic_replace_text(destination: Path, text: str) -> None:
    def writer(output):
        output.write(text.encode("utf-8"))

    _atomic_replace_bytes(destination, writer)


def save_document_embeddings(
    document_id: str,
    embeddings: Any,
    chunk_ids: Sequence[str] | None = None,
    *,
    db_path=DATABASE_PATH,
    embedding_root: str | Path = DEFAULT_EMBEDDING_ROOT,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    dimension: int = DEFAULT_DIMENSION,
) -> dict[str, Any]:
    """Atomically save one document's float32 embedding matrix and manifest."""

    _validate_document_id(document_id)
    if not isinstance(embedding_model, str) or not embedding_model:
        raise ValueError("embedding_model must be a non-empty string.")
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
        raise ValueError("dimension must be a positive integer.")

    try:
        matrix = np.asarray(embeddings, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise EmbeddingStorageError(
            f"Could not convert embeddings for document {document_id}: {exc}"
        ) from exc

    if matrix.ndim != 2 or matrix.shape[1] != dimension:
        actual = matrix.shape if matrix.ndim == 2 else None
        raise EmbeddingStorageError(
            f"Invalid embedding dimensions for document {document_id}: "
            f"expected ({matrix.shape[0] if matrix.ndim == 2 else '?'}, {dimension}), "
            f"actual {actual}."
        )
    if not np.isfinite(matrix).all():
        raise EmbeddingStorageError(
            f"Embeddings for document {document_id} contain non-finite values."
        )

    sqlite_chunks = get_chunks_for_document(document_id, db_path)
    sqlite_chunk_ids = [chunk["chunk_id"] for chunk in sqlite_chunks]
    if chunk_ids is None:
        ordered_chunk_ids = sqlite_chunk_ids
    else:
        try:
            ordered_chunk_ids = list(chunk_ids)
        except TypeError as exc:
            raise EmbeddingStorageError("chunk_ids must be a sequence.") from exc

    if len(ordered_chunk_ids) != matrix.shape[0]:
        raise EmbeddingStorageError(
            f"Embedding row count mismatch for document {document_id}: "
            f"{matrix.shape[0]} rows, {len(ordered_chunk_ids)} chunk IDs."
        )
    if len(set(ordered_chunk_ids)) != len(ordered_chunk_ids):
        raise EmbeddingStorageError(
            f"Duplicate chunk IDs for document {document_id}."
        )
    if ordered_chunk_ids != sqlite_chunk_ids:
        raise EmbeddingStorageError(
            f"Chunk ID order mismatch for document {document_id}; "
            "expected SQLite chunk order."
        )

    manifest = {
        "format_version": FORMAT_VERSION,
        "document_id": document_id,
        "embedding_model": embedding_model,
        "dimension": dimension,
        "dtype": "float32",
        "row_count": int(matrix.shape[0]),
        "chunk_ids": ordered_chunk_ids,
    }

    embedding_path, manifest_path = _embedding_paths(embedding_root, document_id)
    try:
        def npy_writer(output):
            np.save(output, matrix, allow_pickle=False)

        _atomic_replace_bytes(embedding_path, npy_writer)
        _atomic_replace_text(
            manifest_path,
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        )
    except Exception as exc:
        embedding_path.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)
        if isinstance(exc, EmbeddingStorageError):
            raise
        raise EmbeddingStorageError(
            f"Could not save embeddings for document {document_id}: {exc}"
        ) from exc

    return manifest


def load_document_embeddings(
    document_id: str,
    *,
    db_path=DATABASE_PATH,
    embedding_root: str | Path = DEFAULT_EMBEDDING_ROOT,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    dimension: int = DEFAULT_DIMENSION,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load and fully validate one document's embedding set."""

    _validate_document_id(document_id)
    embedding_path, manifest_path = _embedding_paths(embedding_root, document_id)
    if not embedding_path.is_file():
        raise EmbeddingStorageError(
            f"Embedding file missing for document {document_id}: {embedding_path}"
        )
    if not manifest_path.is_file():
        raise EmbeddingStorageError(
            f"Embedding manifest missing for document {document_id}: {manifest_path}"
        )

    try:
        with manifest_path.open("r", encoding="utf-8") as source:
            manifest = json.load(source)
    except (json.JSONDecodeError, OSError) as exc:
        raise EmbeddingStorageError(
            f"Could not read embedding manifest for document {document_id}: {exc}"
        ) from exc
    if not isinstance(manifest, dict):
        raise EmbeddingStorageError(
            f"Embedding manifest for document {document_id} must be an object."
        )

    try:
        matrix = np.load(
            embedding_path,
            allow_pickle=False,
        )
    except (OSError, ValueError, EOFError, pickle.UnpicklingError) as exc:
        raise EmbeddingStorageError(
            f"Could not load embedding file for document {document_id}: {exc}"
        ) from exc

    if manifest.get("format_version") != FORMAT_VERSION:
        raise EmbeddingStorageError(
            f"Unsupported embedding format version for document {document_id}."
        )
    if manifest.get("document_id") != document_id:
        raise EmbeddingStorageError(
            f"Embedding manifest document_id mismatch for document {document_id}."
        )
    if manifest.get("embedding_model") != embedding_model:
        raise EmbeddingStorageError(
            f"Embedding model mismatch for document {document_id}."
        )
    if manifest.get("dimension") != dimension:
        raise EmbeddingStorageError(
            f"Embedding dimension mismatch for document {document_id}: "
            f"manifest={manifest.get('dimension')}, expected={dimension}."
        )
    if manifest.get("dtype") != "float32":
        raise EmbeddingStorageError(
            f"Embedding dtype mismatch for document {document_id}: "
            f"manifest={manifest.get('dtype')}, expected=float32."
        )
    if matrix.dtype != np.dtype("float32"):
        raise EmbeddingStorageError(
            f"Embedding array dtype mismatch for document {document_id}: "
            f"{matrix.dtype}, expected=float32."
        )
    if matrix.ndim != 2 or matrix.shape[1] != dimension:
        raise EmbeddingStorageError(
            f"Embedding array shape mismatch for document {document_id}: "
            f"{matrix.shape}, expected (*, {dimension})."
        )
    if not np.isfinite(matrix).all():
        raise EmbeddingStorageError(
            f"Embedding array contains non-finite values for document {document_id}."
        )

    chunk_ids = manifest.get("chunk_ids")
    if not isinstance(chunk_ids, list) or not all(
        isinstance(chunk_id, str) and chunk_id for chunk_id in chunk_ids
    ):
        raise EmbeddingStorageError(
            f"Embedding manifest chunk_ids are invalid for document {document_id}."
        )
    if len(set(chunk_ids)) != len(chunk_ids):
        raise EmbeddingStorageError(
            f"Embedding manifest contains duplicate chunk IDs for document {document_id}."
        )
    if manifest.get("row_count") != matrix.shape[0]:
        raise EmbeddingStorageError(
            f"Embedding manifest row_count mismatch for document {document_id}."
        )
    if len(chunk_ids) != matrix.shape[0]:
        raise EmbeddingStorageError(
            f"Embedding chunk/row count mismatch for document {document_id}: "
            f"{len(chunk_ids)} IDs, {matrix.shape[0]} rows."
        )

    sqlite_chunks = get_chunks_for_document(document_id, db_path)
    sqlite_chunk_ids = [chunk["chunk_id"] for chunk in sqlite_chunks]
    if chunk_ids != sqlite_chunk_ids:
        raise EmbeddingStorageError(
            f"Chunk ID mismatch for document {document_id}; "
            "manifest does not exactly correspond to SQLite chunks."
        )

    return matrix, manifest


def delete_document_embeddings(
    document_id: str,
    *,
    embedding_root: str | Path = DEFAULT_EMBEDDING_ROOT,
) -> bool:
    """Delete one document's embedding array and manifest."""

    _validate_document_id(document_id)
    embedding_path, manifest_path = _embedding_paths(embedding_root, document_id)
    existed = embedding_path.exists() or manifest_path.exists()
    embedding_path.unlink(missing_ok=True)
    manifest_path.unlink(missing_ok=True)
    return existed
