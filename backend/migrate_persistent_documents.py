"""One-time migration of registered PDFs to persistent chunks and embeddings."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from backend.chunker import chunk_pages
from backend.database import DATABASE_PATH
from backend.document_manager import (
    delete_chunks,
    get_chunks_for_document,
    list_documents,
    save_chunks,
    update_document_status,
)
from backend.embedding_storage import (
    DEFAULT_EMBEDDING_ROOT,
    EmbeddingStorageError,
    load_document_embeddings,
    save_document_embeddings,
)
from backend.embeddings import generate_embeddings
from backend.pdf_reader import extract_text
from backend.config import UPLOAD_ROOT as CONFIG_UPLOAD_ROOT
from backend.config import EMBEDDING_ROOT as CONFIG_EMBEDDING_ROOT


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UPLOAD_ROOT = CONFIG_UPLOAD_ROOT
DEFAULT_EMBEDDING_ROOT = CONFIG_EMBEDDING_ROOT


class MigrationError(RuntimeError):
    """Raised for a document migration failure."""


def _embedding_paths(document_id: str, embedding_root: Path) -> tuple[Path, Path]:
    return embedding_root / f"{document_id}.npy", embedding_root / f"{document_id}.json"


def _documents_need_migration(
    document: dict[str, Any],
    db_path,
    upload_root: Path,
    embedding_root: Path,
    get_chunks_fn,
    load_embeddings_fn,
) -> tuple[bool, str]:
    document_id = document["document_id"]
    chunks = get_chunks_fn(document_id, db_path)
    embedding_path, manifest_path = _embedding_paths(document_id, embedding_root)

    if embedding_path.is_file() and manifest_path.is_file():
        try:
            load_embeddings_fn(document_id, db_path=db_path, embedding_root=embedding_root)
            if chunks:
                return False, "already migrated"
        except Exception as exc:
            return True, f"invalid existing embedding pair: {exc}"

    if embedding_path.is_file() or manifest_path.is_file():
        return True, "incomplete embedding pair"

    if not chunks:
        pdf_path = upload_root / document["stored_filename"]
        if not pdf_path.is_file():
            return True, "missing PDF"
        return True, "missing chunks"

    return True, "missing embeddings"


def migrate_documents(
    dry_run: bool = False,
    *,
    db_path=DATABASE_PATH,
    upload_root: str | Path = DEFAULT_UPLOAD_ROOT,
    embedding_root: str | Path = DEFAULT_EMBEDDING_ROOT,
    extract_text_fn=extract_text,
    chunk_pages_fn=chunk_pages,
    generate_embeddings_fn=generate_embeddings,
    save_chunks_fn=save_chunks,
    save_document_embeddings_fn=save_document_embeddings,
    load_embeddings_fn=load_document_embeddings,
    get_chunks_fn=get_chunks_for_document,
    list_documents_fn=list_documents,
    update_status_fn=update_document_status,
    delete_chunks_fn=delete_chunks,
    logger=None,
) -> dict[str, Any]:
    """Migrate registered completed documents that lack persistent chunks/embeddings."""

    logger = logger or logging.getLogger(__name__)
    upload_root = Path(upload_root)
    embedding_root = Path(embedding_root)
    documents = list_documents_fn(db_path)
    candidates = []
    for document in documents:
        if document.get("status") != "completed":
            continue
        needs_migration, reason = _documents_need_migration(
            document,
            db_path,
            upload_root,
            embedding_root,
            get_chunks_fn,
            load_embeddings_fn,
        )
        if needs_migration:
            candidates.append((document, reason))

    results = []
    for document, reason in candidates:
        document_id = document["document_id"]
        pdf_path = upload_root / document["stored_filename"]
        results.append({
            "document_id": document_id,
            "filename": document["filename"],
            "reason": reason,
            "pdf_exists": pdf_path.is_file(),
            "status": "dry_run" if dry_run else "pending",
        })

    if dry_run:
        return {"dry_run": True, "documents": results}

    for document, reason in candidates:
        document_id = document["document_id"]
        pdf_path = upload_root / document["stored_filename"]

        if reason == "incomplete embedding pair" or reason.startswith("invalid existing embedding pair"):
            logger.warning(
                "Skipping document %s: %s",
                document_id,
                reason,
            )
            continue

        if not pdf_path.is_file():
            logger.error("Migration PDF missing for document %s: %s", document_id, pdf_path)
            update_status_fn(
                document_id,
                "failed",
                total_pages=document.get("total_pages", 0),
                total_chunks=document.get("total_chunks", 0),
                error_message="Migration PDF missing.",
                db_path=db_path,
            )
            for item in results:
                if item["document_id"] == document_id:
                    item["status"] = "failed"
                    break
            continue

        existing_chunks = get_chunks_fn(document_id, db_path)
        embedding_path, manifest_path = _embedding_paths(document_id, embedding_root)
        if embedding_path.is_file() or manifest_path.is_file():
            logger.warning(
                "Skipping document %s: existing embedding file or manifest.",
                document_id,
            )
            continue

        try:
            update_status_fn(
                document_id,
                "processing",
                total_pages=document.get("total_pages", 0),
                total_chunks=0,
                db_path=db_path,
            )

            pages = extract_text_fn(str(pdf_path))
            generated_chunks = chunk_pages_fn(pages, document["filename"])
            if not generated_chunks:
                raise MigrationError("Extraction/chunking produced no chunks.")

            for chunk in generated_chunks:
                chunk["document_id"] = document_id

            if existing_chunks:
                existing_identity = [
                    (
                        chunk["document_name"],
                        chunk["page_number"],
                        chunk["chunk_index"],
                    )
                    for chunk in existing_chunks
                ]
                generated_identity = [
                    (
                        chunk["document_name"],
                        chunk["page_number"],
                        chunk["chunk_index"],
                    )
                    for chunk in generated_chunks
                ]
                if existing_identity != generated_identity:
                    raise MigrationError(
                        "Existing SQLite chunk identities do not match extracted chunks."
                    )
            else:
                save_chunks_fn(document_id, generated_chunks, db_path=db_path)

            persisted_chunks = get_chunks_fn(document_id, db_path)
            chunk_ids = [chunk["chunk_id"] for chunk in persisted_chunks]
            embeddings = generate_embeddings_fn([chunk["text"] for chunk in persisted_chunks])
            save_document_embeddings_fn(
                document_id,
                embeddings,
                chunk_ids=chunk_ids,
                db_path=db_path,
                embedding_root=embedding_root,
            )
            load_embeddings_fn(
                document_id,
                db_path=db_path,
                embedding_root=embedding_root,
            )

            update_status_fn(
                document_id,
                "completed",
                total_pages=len(pages),
                total_chunks=len(persisted_chunks),
                db_path=db_path,
            )

            for item in results:
                if item["document_id"] == document_id:
                    item["status"] = "migrated"
                    break
        except Exception as exc:
            logger.exception("Migration failed for document %s: %s", document_id, exc)
            update_status_fn(
                document_id,
                "failed",
                total_pages=document.get("total_pages", 0),
                total_chunks=len(existing_chunks),
                db_path=db_path,
            )
            for item in results:
                if item["document_id"] == document_id:
                    item["status"] = "failed"
                    break

    return {"dry_run": False, "documents": results}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Migrate registered PDFs to persistent chunks and embeddings."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report migration candidates without writing.",
    )
    args = parser.parse_args()
    report = migrate_documents(dry_run=args.dry_run)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
