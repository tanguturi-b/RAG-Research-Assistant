"""Restore persisted documents into the in-memory vector store."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from backend.embedding_storage import (
    EmbeddingStorageError,
    load_document_embeddings,
)


class RestorationService:
    """Load completed documents and rebuild in-memory retrieval indexes."""

    def __init__(
        self,
        vector_store,
        retrieval_service,
        *,
        db_path,
        list_documents,
        get_chunks_for_document,
        embedding_root: str | Path,
        logger=None,
    ) -> None:
        self.vector_store = vector_store
        self.retrieval_service = retrieval_service
        self.db_path = db_path
        self.list_documents = list_documents
        self.get_chunks_for_document = get_chunks_for_document
        self.embedding_root = Path(embedding_root)
        self.logger = logger or logging.getLogger(__name__)
        self.last_skipped_documents: list[dict[str, Any]] = []

    def restore(self) -> dict[str, Any]:
        """Restore valid completed documents and rebuild retrieval indexes."""

        try:
            documents = self.list_documents(self.db_path)
        except Exception as exc:
            self.logger.exception("Could not list documents for restoration: %s", exc)
            self.last_skipped_documents = []
            return {"restored_documents": 0, "skipped_documents": 0}

        completed_documents = [
            document
            for document in documents
            if document.get("status") == "completed"
        ]

        valid_sets = []
        skipped = 0
        skipped_documents = []
        for document in completed_documents:
            document_id = document.get("document_id")
            if not isinstance(document_id, str) or not document_id:
                skipped += 1
                skipped_documents.append({
                    "document_id": None,
                    "reason": "Document has no valid document_id.",
                })
                continue

            try:
                chunks = self.get_chunks_for_document(document_id, self.db_path)
                embeddings, manifest = load_document_embeddings(
                    document_id,
                    db_path=self.db_path,
                    embedding_root=self.embedding_root,
                )

                if len(chunks) != embeddings.shape[0]:
                    raise EmbeddingStorageError(
                        f"Chunk/embedding count mismatch: "
                        f"{len(chunks)} chunks, {embeddings.shape[0]} rows."
                    )
                manifest_chunk_ids = manifest.get("chunk_ids")
                sqlite_chunk_ids = [chunk["chunk_id"] for chunk in chunks]
                if manifest_chunk_ids != sqlite_chunk_ids:
                    raise EmbeddingStorageError(
                        "Chunk ID manifest/order mismatch."
                    )

                valid_sets.append((chunks, embeddings))
            except Exception as exc:
                skipped += 1
                skipped_documents.append({
                    "document_id": document_id,
                    "reason": str(exc),
                })
                self.logger.exception(
                    "Skipping document %s during embedding restoration: %s",
                    document_id,
                    exc,
                )

        reranker = getattr(self.retrieval_service, "reranker", None)
        all_chunks = []
        embedding_parts = []
        for chunks, embeddings in valid_sets:
            all_chunks.extend(chunks)
            embedding_parts.append(np.asarray(embeddings, dtype=np.float32))

        self.vector_store.chunks = all_chunks
        if embedding_parts:
            # Single concatenate avoids repeated vstack reallocations.
            self.vector_store.embeddings = np.concatenate(embedding_parts, axis=0)
        else:
            self.vector_store.embeddings = np.empty(
                (0, self.vector_store.dimension),
                dtype=np.float32,
            )

        self.retrieval_service.reranker = reranker
        self.retrieval_service.refresh()

        self.last_skipped_documents = skipped_documents
        return {
            "restored_documents": len(valid_sets),
            "skipped_documents": skipped,
        }
