
import pytest

from backend.database import initialize_database
from backend.document_manager import (
    register_document,
    get_document,
    list_documents,
    update_document_status,
    delete_document
)


@pytest.fixture
def test_db(tmp_path):
    db_path = tmp_path / "test_research.db"
    initialize_database(db_path)
    return db_path


def test_register_document(test_db):
    document = register_document(
        "doc-001",
        "paper.pdf",
        "stored-001.pdf",
        db_path=test_db
    )

    assert document["document_id"] == "doc-001"
    assert document["filename"] == "paper.pdf"
    assert document["status"] == "processing"


def test_get_nonexistent_document(test_db):
    document = get_document("unknown", test_db)

    assert document is None


def test_list_documents(test_db):
    register_document(
        "doc-001", "paper1.pdf", "stored1.pdf",
        db_path=test_db
    )

    register_document(
        "doc-002", "paper2.pdf", "stored2.pdf",
        db_path=test_db
    )

    documents = list_documents(test_db)

    assert len(documents) == 2


def test_update_document_status(test_db):
    register_document(
        "doc-001", "paper.pdf", "stored.pdf",
        db_path=test_db
    )

    updated = update_document_status(
        "doc-001",
        "completed",
        total_pages=10,
        total_chunks=25,
        db_path=test_db
    )

    document = get_document("doc-001", test_db)

    assert updated is True
    assert document["status"] == "completed"
    assert document["total_pages"] == 10
    assert document["total_chunks"] == 25


def test_update_nonexistent_document(test_db):
    updated = update_document_status(
        "unknown",
        "completed",
        db_path=test_db
    )

    assert updated is False


def test_delete_document(test_db):
    register_document(
        "doc-001", "paper.pdf", "stored.pdf",
        db_path=test_db
    )

    deleted = delete_document("doc-001", test_db)

    assert deleted is True
    assert get_document("doc-001", test_db) is None


def test_delete_nonexistent_document(test_db):
    deleted = delete_document("unknown", test_db)

    assert deleted is False


def test_duplicate_document_id_rejected(test_db):
    register_document(
        "doc-001", "paper.pdf", "stored1.pdf",
        db_path=test_db
    )

    with pytest.raises(Exception):
        register_document(
            "doc-001", "another.pdf", "stored2.pdf",
            db_path=test_db
        )
