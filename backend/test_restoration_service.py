import json
import logging

import numpy as np
import pytest

from backend.database import initialize_database
from backend.document_manager import (
    get_chunks_for_document,
    list_documents,
    register_document,
    save_chunks,
    update_document_status,
)
from backend.embedding_storage import save_document_embeddings
from backend.restoration_service import RestorationService
from backend.vector_store import VectorStore


class FakeRetrievalService:

    def __init__(self, reranker=None):
        self.reranker = reranker
        self.refresh_count = 0

    def refresh(self):
        self.refresh_count += 1


def prepare_document(tmp_path, db_path, document_id, filename, texts):
    register_document(document_id, filename, f"{document_id}.pdf", db_path=db_path)
    update_document_status(
        document_id,
        "completed",
        total_pages=1,
        total_chunks=len(texts),
        db_path=db_path,
    )
    save_chunks(
        document_id,
        [
            {
                "document_name": filename,
                "page_number": 1,
                "chunk_index": index,
                "text": text,
            }
            for index, text in enumerate(texts)
        ],
        db_path=db_path,
    )
    save_document_embeddings(
        document_id,
        np.eye(384, dtype=np.float32)[:len(texts)],
        db_path=db_path,
        embedding_root=tmp_path / "embeddings",
    )


def make_service(tmp_path, db_path):
    vector_store = VectorStore(dimension=384)
    reranker = object()
    retrieval_service = FakeRetrievalService(reranker=reranker)
    service = RestorationService(
        vector_store,
        retrieval_service,
        db_path=db_path,
        list_documents=list_documents,
        get_chunks_for_document=get_chunks_for_document,
        embedding_root=tmp_path / "embeddings",
        logger=logging.getLogger("test.restoration"),
    )
    return vector_store, retrieval_service, service, reranker


@pytest.fixture
def restoration_db(tmp_path):
    db_path = tmp_path / "test.db"
    initialize_database(db_path)
    return tmp_path, db_path


def test_successful_restoration_multiple_documents_and_retrieval(restoration_db):
    tmp_path, db_path = restoration_db
    prepare_document(tmp_path, db_path, "doc-1", "one.pdf", ["One"])
    prepare_document(tmp_path, db_path, "doc-2", "two.pdf", ["Two", "Three"])
    vector_store, retrieval_service, service, reranker = make_service(tmp_path, db_path)

    result = service.restore()

    assert result == {"restored_documents": 2, "skipped_documents": 0}
    assert len(vector_store.chunks) == 3
    assert vector_store.embeddings.shape == (3, 384)
    assert retrieval_service.refresh_count == 1
    assert retrieval_service.reranker is reranker

    found = vector_store.search(np.eye(384, dtype=np.float32)[0], top_k=1)
    assert found


def test_empty_database(restoration_db):
    tmp_path, db_path = restoration_db
    vector_store, retrieval_service, service, _ = make_service(tmp_path, db_path)

    result = service.restore()

    assert result == {"restored_documents": 0, "skipped_documents": 0}
    assert vector_store.chunks == []
    assert retrieval_service.refresh_count == 1


def test_missing_embedding_file(restoration_db):
    tmp_path, db_path = restoration_db
    prepare_document(tmp_path, db_path, "doc-1", "one.pdf", ["One"])
    (tmp_path / "embeddings" / "doc-1.npy").unlink()
    _, _, service, _ = make_service(tmp_path, db_path)

    result = service.restore()

    assert result == {"restored_documents": 0, "skipped_documents": 1}


def test_corrupted_embedding_file(restoration_db):
    tmp_path, db_path = restoration_db
    prepare_document(tmp_path, db_path, "doc-1", "one.pdf", ["One"])
    (tmp_path / "embeddings" / "doc-1.npy").write_bytes(b"corrupt")
    _, _, service, _ = make_service(tmp_path, db_path)

    result = service.restore()

    assert result == {"restored_documents": 0, "skipped_documents": 1}


def test_mismatched_chunk_ids(restoration_db):
    tmp_path, db_path = restoration_db
    prepare_document(tmp_path, db_path, "doc-1", "one.pdf", ["One", "Two"])
    manifest_path = tmp_path / "embeddings" / "doc-1.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["chunk_ids"] = list(reversed(manifest["chunk_ids"]))
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    _, _, service, _ = make_service(tmp_path, db_path)

    result = service.restore()

    assert result == {"restored_documents": 0, "skipped_documents": 1}


def test_restore_is_not_duplicate(restoration_db):
    tmp_path, db_path = restoration_db
    prepare_document(tmp_path, db_path, "doc-1", "one.pdf", ["One", "Two"])
    vector_store, _, service, _ = make_service(tmp_path, db_path)

    service.restore()
    service.restore()

    assert len(vector_store.chunks) == 2
    assert vector_store.embeddings.shape == (2, 384)
