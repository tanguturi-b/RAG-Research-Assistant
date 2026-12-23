import sqlite3

import pytest

from backend.database import initialize_database
from backend.document_manager import (
    delete_chunks,
    get_chunks,
    get_chunks_for_document,
    register_document,
    save_chunks,
)


@pytest.fixture
def test_db(tmp_path):
    db_path = tmp_path / "test_research.db"
    initialize_database(db_path)
    register_document(
        "doc-001",
        "paper.pdf",
        "stored-001.pdf",
        db_path=db_path,
    )
    return db_path


def chunk(page=1, index=0, text="Chunk text"):
    return {
        "document_name": "paper.pdf",
        "page_number": page,
        "chunk_index": index,
        "text": text,
    }


def test_save_and_retrieve_chunks(test_db):
    save_chunks(
        "doc-001",
        [chunk(page=1, index=0), chunk(page=1, index=1, text="Second")],
        db_path=test_db,
    )

    document_chunks = get_chunks_for_document("doc-001", test_db)

    assert [item["chunk_index"] for item in document_chunks] == [0, 1]
    assert document_chunks[0]["document_name"] == "paper.pdf"
    assert document_chunks[0]["chunk_id"]
    assert get_chunks(test_db) == document_chunks


def test_chunk_ids_are_stable(test_db):
    save_chunks("doc-001", [chunk()], db_path=test_db)
    first = get_chunks_for_document("doc-001", test_db)[0]["chunk_id"]

    delete_chunks("doc-001", test_db)
    save_chunks("doc-001", [chunk()], db_path=test_db)
    second = get_chunks_for_document("doc-001", test_db)[0]["chunk_id"]

    assert first == second


def test_duplicate_chunk_identity_rejected(test_db):
    save_chunks("doc-001", [chunk()], db_path=test_db)

    with pytest.raises(sqlite3.IntegrityError):
        save_chunks("doc-001", [chunk(text="Duplicate")], db_path=test_db)

    assert len(get_chunks_for_document("doc-001", test_db)) == 1


def test_duplicate_chunk_id_rejected(test_db):
    duplicate_id = "fixed-chunk-id"
    save_chunks(
        "doc-001",
        [dict(chunk(), chunk_id=duplicate_id)],
        db_path=test_db,
    )

    with pytest.raises(sqlite3.IntegrityError):
        save_chunks(
            "doc-001",
            [dict(chunk(page=1, index=1), chunk_id=duplicate_id)],
            db_path=test_db,
        )


def test_delete_chunks(test_db):
    save_chunks(
        "doc-001",
        [chunk(page=1, index=0), chunk(page=1, index=1)],
        db_path=test_db,
    )

    deleted = delete_chunks("doc-001", test_db)

    assert deleted == 2
    assert get_chunks_for_document("doc-001", test_db) == []


def test_save_transaction_rolls_back_partial_batch(test_db):
    with pytest.raises(sqlite3.IntegrityError):
        save_chunks(
            "doc-001",
            [
                chunk(page=1, index=0, text="First"),
                chunk(page=1, index=0, text="Duplicate"),
            ],
            db_path=test_db,
        )

    assert get_chunks_for_document("doc-001", test_db) == []


def test_chunks_cascade_when_document_is_deleted(test_db):
    save_chunks("doc-001", [chunk()], db_path=test_db)

    from backend.document_manager import delete_document

    assert delete_document("doc-001", test_db) is True
    assert get_chunks_for_document("doc-001", test_db) == []
