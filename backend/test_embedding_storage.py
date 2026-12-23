import json

import numpy as np
import pytest

from backend.database import initialize_database
from backend.document_manager import (
    get_chunks_for_document,
    register_document,
    save_chunks,
)
from backend.embedding_storage import (
    EmbeddingStorageError,
    delete_document_embeddings,
    load_document_embeddings,
    save_document_embeddings,
)


@pytest.fixture
def embedding_db(tmp_path):
    db_path = tmp_path / "test_research.db"
    embedding_root = tmp_path / "embeddings"
    initialize_database(db_path)
    register_document(
        "doc-001",
        "paper.pdf",
        "stored-001.pdf",
        db_path=db_path,
    )
    save_chunks(
        "doc-001",
        [
            {
                "document_name": "paper.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "text": "First",
            },
            {
                "document_name": "paper.pdf",
                "page_number": 1,
                "chunk_index": 1,
                "text": "Second",
            },
        ],
        db_path=db_path,
    )
    return db_path, embedding_root


def test_save_and_load_embeddings(embedding_db):
    db_path, embedding_root = embedding_db

    manifest = save_document_embeddings(
        "doc-001",
        np.ones((2, 384), dtype=np.float64),
        db_path=db_path,
        embedding_root=embedding_root,
    )

    matrix, loaded_manifest = load_document_embeddings(
        "doc-001",
        db_path=db_path,
        embedding_root=embedding_root,
    )

    assert matrix.shape == (2, 384)
    assert matrix.dtype == np.float32
    assert loaded_manifest == manifest
    assert manifest["dtype"] == "float32"
    assert manifest["row_count"] == 2
    assert manifest["dimension"] == 384
    assert manifest["chunk_ids"] == [
        chunk["chunk_id"]
        for chunk in get_chunks_for_document("doc-001", db_path)
    ]


def test_delete_embeddings(embedding_db):
    db_path, embedding_root = embedding_db
    save_document_embeddings(
        "doc-001",
        np.ones((2, 384), dtype=np.float32),
        db_path=db_path,
        embedding_root=embedding_root,
    )

    assert delete_document_embeddings(
        "doc-001",
        embedding_root=embedding_root,
    ) is True
    assert not (embedding_root / "doc-001.npy").exists()
    assert not (embedding_root / "doc-001.json").exists()


def test_missing_embedding_file(embedding_db):
    db_path, embedding_root = embedding_db
    save_document_embeddings(
        "doc-001",
        np.ones((2, 384), dtype=np.float32),
        db_path=db_path,
        embedding_root=embedding_root,
    )
    (embedding_root / "doc-001.npy").unlink()

    with pytest.raises(EmbeddingStorageError, match="Embedding file missing"):
        load_document_embeddings(
            "doc-001",
            db_path=db_path,
            embedding_root=embedding_root,
        )


def test_missing_manifest(embedding_db):
    db_path, embedding_root = embedding_db
    save_document_embeddings(
        "doc-001",
        np.ones((2, 384), dtype=np.float32),
        db_path=db_path,
        embedding_root=embedding_root,
    )
    (embedding_root / "doc-001.json").unlink()

    with pytest.raises(EmbeddingStorageError, match="Embedding manifest missing"):
        load_document_embeddings(
            "doc-001",
            db_path=db_path,
            embedding_root=embedding_root,
        )


def test_corrupted_embedding_file(embedding_db):
    db_path, embedding_root = embedding_db
    save_document_embeddings(
        "doc-001",
        np.ones((2, 384), dtype=np.float32),
        db_path=db_path,
        embedding_root=embedding_root,
    )
    (embedding_root / "doc-001.npy").write_bytes(b"not a numpy array")

    with pytest.raises(EmbeddingStorageError, match="Could not load"):
        load_document_embeddings(
            "doc-001",
            db_path=db_path,
            embedding_root=embedding_root,
        )


def test_corrupted_manifest(embedding_db):
    db_path, embedding_root = embedding_db
    save_document_embeddings(
        "doc-001",
        np.ones((2, 384), dtype=np.float32),
        db_path=db_path,
        embedding_root=embedding_root,
    )
    (embedding_root / "doc-001.json").write_text("{", encoding="utf-8")

    with pytest.raises(EmbeddingStorageError, match="Could not read"):
        load_document_embeddings(
            "doc-001",
            db_path=db_path,
            embedding_root=embedding_root,
        )


def test_incorrect_dimensions_rejected_on_save(embedding_db):
    db_path, embedding_root = embedding_db

    with pytest.raises(EmbeddingStorageError, match="Invalid embedding dimensions"):
        save_document_embeddings(
            "doc-001",
            np.ones((2, 128), dtype=np.float32),
            db_path=db_path,
            embedding_root=embedding_root,
        )


def test_incorrect_array_dimensions_rejected_on_load(embedding_db):
    db_path, embedding_root = embedding_db
    save_document_embeddings(
        "doc-001",
        np.ones((2, 384), dtype=np.float32),
        db_path=db_path,
        embedding_root=embedding_root,
    )
    np.save(
        embedding_root / "doc-001.npy",
        np.ones((2, 128), dtype=np.float32),
        allow_pickle=False,
    )

    with pytest.raises(EmbeddingStorageError, match="shape mismatch"):
        load_document_embeddings(
            "doc-001",
            db_path=db_path,
            embedding_root=embedding_root,
        )


def test_incorrect_dtype_rejected_on_load(embedding_db):
    db_path, embedding_root = embedding_db
    save_document_embeddings(
        "doc-001",
        np.ones((2, 384), dtype=np.float32),
        db_path=db_path,
        embedding_root=embedding_root,
    )
    np.save(
        embedding_root / "doc-001.npy",
        np.ones((2, 384), dtype=np.float64),
        allow_pickle=False,
    )

    with pytest.raises(EmbeddingStorageError, match="dtype mismatch"):
        load_document_embeddings(
            "doc-001",
            db_path=db_path,
            embedding_root=embedding_root,
        )


def test_non_finite_embeddings_rejected(embedding_db):
    db_path, embedding_root = embedding_db

    with pytest.raises(EmbeddingStorageError, match="non-finite"):
        save_document_embeddings(
            "doc-001",
            np.array([[np.nan] * 384, [0.0] * 384], dtype=np.float32),
            db_path=db_path,
            embedding_root=embedding_root,
        )


def test_chunk_id_mismatch_rejected(embedding_db):
    db_path, embedding_root = embedding_db
    sqlite_chunks = get_chunks_for_document("doc-001", db_path)

    with pytest.raises(EmbeddingStorageError, match="order mismatch"):
        save_document_embeddings(
            "doc-001",
            np.ones((2, 384), dtype=np.float32),
            chunk_ids=[sqlite_chunks[1]["chunk_id"], sqlite_chunks[0]["chunk_id"]],
            db_path=db_path,
            embedding_root=embedding_root,
        )
