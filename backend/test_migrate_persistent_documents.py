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
from backend.embedding_storage import load_document_embeddings, save_document_embeddings
from backend.migrate_persistent_documents import migrate_documents


@pytest.fixture
def migration_env(tmp_path):
    db_path = tmp_path / "test.db"
    upload_root = tmp_path / "uploads"
    embedding_root = tmp_path / "embeddings"
    upload_root.mkdir()
    initialize_database(db_path)
    return tmp_path, db_path, upload_root, embedding_root


def register_completed(db_path, document_id="doc-1", filename="paper.pdf", stored_filename="stored.pdf"):
    register_document(
        document_id,
        filename,
        stored_filename,
        db_path=db_path,
    )
    update_document_status(
        document_id,
        "completed",
        total_pages=1,
        total_chunks=2,
        db_path=db_path,
    )


def fake_extract(pdf_path):
    return [{"page_number": 1, "text": "Page text"}]


def fake_chunk(pages, document_name):
    return [
        {
            "document_name": document_name,
            "page_number": 1,
            "chunk_index": 0,
            "text": "First",
        },
        {
            "document_name": document_name,
            "page_number": 1,
            "chunk_index": 1,
            "text": "Second",
        },
    ]


def fake_embeddings(texts):
    return np.eye(384, dtype=np.float32)[:len(texts)]


def test_successful_migration(migration_env):
    tmp_path, db_path, upload_root, embedding_root = migration_env
    register_completed(db_path)
    (upload_root / "stored.pdf").write_bytes(b"%PDF")

    report = migrate_documents(
        db_path=db_path,
        upload_root=upload_root,
        embedding_root=embedding_root,
        extract_text_fn=fake_extract,
        chunk_pages_fn=fake_chunk,
        generate_embeddings_fn=fake_embeddings,
    )

    assert report["documents"][0]["status"] == "migrated"
    chunks = get_chunks_for_document("doc-1", db_path)
    assert [chunk["chunk_index"] for chunk in chunks] == [0, 1]
    matrix, manifest = load_document_embeddings(
        "doc-1",
        db_path=db_path,
        embedding_root=embedding_root,
    )
    assert matrix.shape == (2, 384)
    assert manifest["chunk_ids"] == [chunk["chunk_id"] for chunk in chunks]
    assert list_documents(db_path)[0]["status"] == "completed"


def test_already_migrated_document_is_skipped(migration_env):
    tmp_path, db_path, upload_root, embedding_root = migration_env
    register_completed(db_path)
    (upload_root / "stored.pdf").write_bytes(b"%PDF")
    save_chunks(
        "doc-1",
        fake_chunk([{"page_number": 1, "text": "unused"}], "paper.pdf"),
        db_path=db_path,
    )
    chunks = get_chunks_for_document("doc-1", db_path)
    save_document_embeddings(
        "doc-1",
        fake_embeddings([chunk["text"] for chunk in chunks]),
        chunk_ids=[chunk["chunk_id"] for chunk in chunks],
        db_path=db_path,
        embedding_root=embedding_root,
    )

    report = migrate_documents(
        dry_run=True,
        db_path=db_path,
        upload_root=upload_root,
        embedding_root=embedding_root,
    )

    assert report["documents"] == []


def test_missing_pdf(migration_env):
    tmp_path, db_path, upload_root, embedding_root = migration_env
    register_completed(db_path)

    report = migrate_documents(
        db_path=db_path,
        upload_root=upload_root,
        embedding_root=embedding_root,
        extract_text_fn=fake_extract,
        chunk_pages_fn=fake_chunk,
        generate_embeddings_fn=fake_embeddings,
    )

    assert report["documents"][0]["status"] == "failed"
    assert list_documents(db_path)[0]["status"] == "failed"


def test_persistence_failure(migration_env, monkeypatch):
    tmp_path, db_path, upload_root, embedding_root = migration_env
    register_completed(db_path)
    (upload_root / "stored.pdf").write_bytes(b"%PDF")

    def fail_embeddings(*args, **kwargs):
        raise RuntimeError("embedding persistence failed")

    report = migrate_documents(
        db_path=db_path,
        upload_root=upload_root,
        embedding_root=embedding_root,
        extract_text_fn=fake_extract,
        chunk_pages_fn=fake_chunk,
        generate_embeddings_fn=fake_embeddings,
        save_document_embeddings_fn=fail_embeddings,
    )

    assert report["documents"][0]["status"] == "failed"
    assert list_documents(db_path)[0]["status"] == "failed"


def test_dry_run_reports_candidate(migration_env):
    tmp_path, db_path, upload_root, embedding_root = migration_env
    register_completed(db_path)
    (upload_root / "stored.pdf").write_bytes(b"%PDF")

    report = migrate_documents(
        dry_run=True,
        db_path=db_path,
        upload_root=upload_root,
        embedding_root=embedding_root,
    )

    assert report["dry_run"] is True
    assert report["documents"][0]["document_id"] == "doc-1"
    assert report["documents"][0]["pdf_exists"] is True
