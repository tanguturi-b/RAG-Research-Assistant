import os
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import backend.main as main_module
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
from backend.retrieval_service import RetrievalService
from backend.vector_store import VectorStore


SAMPLE_PDF_BYTES = b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\n%%EOF\n"


@pytest.fixture
def isolated_pdf_env(monkeypatch, tmp_path):
    db_path = tmp_path / "test.db"
    upload_root = tmp_path / "uploads"
    embedding_root = tmp_path / "embeddings"
    upload_root.mkdir(parents=True, exist_ok=True)
    embedding_root.mkdir(parents=True, exist_ok=True)
    initialize_database(db_path)

    store = VectorStore(dimension=384)
    retrieval = RetrievalService(
        store,
        lambda texts: np.ones((len(texts), 384), dtype=np.float32),
    )
    restoration = RestorationService(
        store,
        retrieval,
        db_path=db_path,
        list_documents=list_documents,
        get_chunks_for_document=get_chunks_for_document,
        embedding_root=embedding_root,
    )

    monkeypatch.setattr(main_module, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(main_module, "DATABASE_PATH", db_path)
    monkeypatch.setattr(main_module, "DEFAULT_EMBEDDING_ROOT", embedding_root)
    monkeypatch.setattr(main_module, "vector_store", store)
    monkeypatch.setattr(main_module, "retrieval_service", retrieval)
    monkeypatch.setattr(main_module, "restoration_service", restoration)
    monkeypatch.setattr(main_module, "initialize_database", lambda: initialize_database(db_path))
    monkeypatch.setattr(
        main_module,
        "register_document",
        lambda **kwargs: register_document(db_path=db_path, **kwargs),
    )
    monkeypatch.setattr(
        main_module,
        "get_document",
        lambda doc_id: __import__("backend.document_manager", fromlist=["get_document"]).get_document(doc_id, db_path=db_path),
    )
    monkeypatch.setattr(
        main_module,
        "list_documents",
        lambda: list_documents(db_path=db_path),
    )
    monkeypatch.setattr(
        main_module,
        "delete_document",
        lambda doc_id: __import__("backend.document_manager", fromlist=["delete_document"]).delete_document(doc_id, db_path=db_path),
    )
    monkeypatch.setattr(
        main_module,
        "save_chunks",
        lambda doc_id, chunks: save_chunks(doc_id, chunks, db_path=db_path),
    )
    monkeypatch.setattr(
        main_module,
        "get_chunks_for_document",
        lambda doc_id: get_chunks_for_document(doc_id, db_path=db_path),
    )
    monkeypatch.setattr(
        main_module,
        "delete_chunks",
        lambda doc_id: __import__("backend.document_manager", fromlist=["delete_chunks"]).delete_chunks(doc_id, db_path=db_path),
    )
    monkeypatch.setattr(
        main_module,
        "save_document_embeddings",
        lambda doc_id, emb, chunk_ids=None: save_document_embeddings(
            doc_id,
            emb,
            chunk_ids=chunk_ids,
            db_path=db_path,
            embedding_root=embedding_root,
        ),
    )
    monkeypatch.setattr(
        main_module,
        "delete_document_embeddings",
        lambda doc_id: __import__("backend.embedding_storage", fromlist=["delete_document_embeddings"]).delete_document_embeddings(
            doc_id,
            embedding_root=embedding_root,
        ),
    )
    monkeypatch.setattr(
        main_module,
        "update_document_status",
        lambda **kwargs: update_document_status(db_path=db_path, **kwargs),
    )
    monkeypatch.setattr(
        main_module,
        "extract_text",
        lambda path: [{"page_number": 1, "text": "Sample PDF content"}],
    )
    monkeypatch.setattr(
        main_module,
        "chunk_pages",
        lambda pages, name: [
            {
                "document_name": name,
                "page_number": 1,
                "chunk_index": 0,
                "text": "Sample PDF content",
            }
        ],
    )
    monkeypatch.setattr(
        main_module,
        "generate_embeddings",
        lambda texts: np.ones((len(texts), 384), dtype=np.float32),
    )

    return tmp_path, db_path, upload_root


def test_preview_previously_uploaded_pdf_inline_and_download(isolated_pdf_env):
    _, db_path, upload_root = isolated_pdf_env
    doc_id = "a" * 32
    stored_filename = f"{doc_id}.pdf"
    (upload_root / stored_filename).write_bytes(SAMPLE_PDF_BYTES)
    register_document(
        document_id=doc_id,
        filename="research paper.pdf",
        stored_filename=stored_filename,
        status="completed",
        db_path=db_path,
    )

    with TestClient(main_module.app) as client:
        inline_resp = client.get(f"/documents/{doc_id}/file")
        dl_resp = client.get(f"/documents/{doc_id}/file?download=true")

    assert inline_resp.status_code == 200
    assert inline_resp.headers["content-type"] == "application/pdf"
    assert inline_resp.content == SAMPLE_PDF_BYTES
    assert inline_resp.headers["content-disposition"].startswith("inline;")
    assert 'filename="research paper.pdf"' in inline_resp.headers["content-disposition"]
    assert inline_resp.headers["x-content-type-options"] == "nosniff"
    assert inline_resp.headers["cache-control"] == "no-store"

    assert dl_resp.status_code == 200
    assert dl_resp.headers["content-disposition"].startswith("attachment;")
    assert dl_resp.content == SAMPLE_PDF_BYTES


def test_upload_preview_and_delete_roundtrip(isolated_pdf_env):
    with TestClient(main_module.app) as client:
        upload_resp = client.post(
            "/upload-pdf",
            files={"file": ("uploaded.pdf", SAMPLE_PDF_BYTES, "application/pdf")},
        )
        assert upload_resp.status_code == 200
        doc_id = upload_resp.json()["document_id"]

        preview_resp = client.get(f"/documents/{doc_id}/file")
        assert preview_resp.status_code == 200
        assert preview_resp.headers["content-type"] == "application/pdf"
        assert preview_resp.content == SAMPLE_PDF_BYTES

        del_resp = client.delete(f"/documents/{doc_id}")
        assert del_resp.status_code == 200
        assert del_resp.json() == {"document_id": doc_id, "status": "deleted"}

        after_del = client.get(f"/documents/{doc_id}/file")
        assert after_del.status_code == 404


def test_missing_document_id_and_missing_file_return_404_without_path_leak(isolated_pdf_env):
    tmp_path, db_path, _ = isolated_pdf_env
    doc_id = "b" * 32
    register_document(
        document_id=doc_id,
        filename="vanished.pdf",
        stored_filename=f"{doc_id}.pdf",
        status="completed",
        db_path=db_path,
    )

    with TestClient(main_module.app) as client:
        missing_doc = client.get("/documents/does-not-exist/file")
        missing_file = client.get(f"/documents/{doc_id}/file")

    assert missing_doc.status_code == 404
    assert missing_file.status_code == 404
    assert str(tmp_path) not in missing_file.text


@pytest.mark.parametrize(
    "bad_id",
    [
        "..",
        "..%2Fsecret",
        "bad%5Cname",
        "abc..def",
    ],
)
def test_path_traversal_document_ids_rejected(isolated_pdf_env, bad_id):
    with TestClient(main_module.app) as client:
        resp = client.get(f"/documents/{bad_id}/file")

    assert resp.status_code in (400, 404)


def test_malicious_stored_filename_and_outside_symlink_blocked(isolated_pdf_env):
    tmp_path, db_path, upload_root = isolated_pdf_env
    secret_file = tmp_path / "secret.pdf"
    secret_file.write_bytes(b"%PDF-1.4\nSECRET\n")

    # 1. Traversal string in stored_filename column
    traversal_id = "c" * 32
    register_document(
        document_id=traversal_id,
        filename="evil.pdf",
        stored_filename="../secret.pdf",
        status="completed",
        db_path=db_path,
    )

    with TestClient(main_module.app) as client:
        resp = client.get(f"/documents/{traversal_id}/file")

    assert resp.status_code == 404
    assert str(tmp_path) not in resp.text
    assert b"SECRET" not in resp.content

    # 2. Symlink inside uploads pointing outside UPLOAD_ROOT (if OS permits symlinks)
    symlink_id = "d" * 32
    symlink_path = upload_root / f"{symlink_id}.pdf"
    try:
        os.symlink(secret_file, symlink_path)
    except OSError:
        pytest.skip("OS does not permit creating symlinks without elevated privileges.")

    register_document(
        document_id=symlink_id,
        filename="link.pdf",
        stored_filename=f"{symlink_id}.pdf",
        status="completed",
        db_path=db_path,
    )

    with TestClient(main_module.app) as client:
        sym_resp = client.get(f"/documents/{symlink_id}/file")

    assert sym_resp.status_code == 404
    assert b"SECRET" not in sym_resp.content


def test_filename_sanitization_strips_unsafe_characters(isolated_pdf_env):
    _, db_path, upload_root = isolated_pdf_env
    doc_id = "e" * 32
    stored_filename = f"{doc_id}.pdf"
    (upload_root / stored_filename).write_bytes(SAMPLE_PDF_BYTES)
    register_document(
        document_id=doc_id,
        filename='C:\\evil\\bad"name;\r\nfile.txt',
        stored_filename=stored_filename,
        status="completed",
        db_path=db_path,
    )

    with TestClient(main_module.app) as client:
        resp = client.get(f"/documents/{doc_id}/file")

    assert resp.status_code == 200
    cd = resp.headers["content-disposition"]
    assert "\r" not in cd and "\n" not in cd
    assert "C:\\evil" not in cd
    assert ".pdf" in cd
