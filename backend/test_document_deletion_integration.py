from concurrent.futures import ThreadPoolExecutor
import logging
import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient

import backend.main as main_module
from backend.database import initialize_database as real_initialize_database
from backend.document_manager import (
    delete_chunks as real_delete_chunks,
    delete_document as real_delete_document,
    get_chunks_for_document as real_get_chunks_for_document,
    get_document as real_get_document,
    list_documents as real_list_documents,
    register_document as real_register_document,
    save_chunks as real_save_chunks,
    update_document_status as real_update_document_status,
)
from backend.embedding_storage import (
    delete_document_embeddings as real_delete_document_embeddings,
    save_document_embeddings as real_save_document_embeddings,
)
from backend.restoration_service import RestorationService
from backend.retrieval_service import RetrievalService
from backend.vector_store import VectorStore


DIMENSION = 384


def _unit_vector(index: int) -> np.ndarray:
    vector = np.zeros(DIMENSION, dtype=np.float32)
    vector[index] = 1.0
    return vector


def _fake_embeddings(texts: list[str]) -> np.ndarray:
    vectors = []
    for text in texts:
        lower = text.lower()
        if "alpha" in lower:
            vectors.append(_unit_vector(0))
        elif "beta" in lower:
            vectors.append(_unit_vector(1))
        else:
            vectors.append(_unit_vector(2))
    return np.vstack(vectors)


@pytest.fixture
def isolated_env(monkeypatch, tmp_path):
    db_path = tmp_path / "research.db"
    upload_root = tmp_path / "uploads"
    embedding_root = tmp_path / "embeddings"
    upload_root.mkdir()
    embedding_root.mkdir()

    def init_db():
        return real_initialize_database(db_path)

    def register_doc(
        document_id,
        filename,
        stored_filename,
        status="processing",
        content_hash=None,
    ):
        return real_register_document(
            document_id,
            filename,
            stored_filename,
            status=status,
            db_path=db_path,
            content_hash=content_hash,
        )

    def get_doc(document_id):
        return real_get_document(document_id, db_path=db_path)

    def list_docs():
        return real_list_documents(db_path=db_path)

    def update_status(
        document_id,
        status,
        total_pages=0,
        total_chunks=0,
        error_message=None,
    ):
        return real_update_document_status(
            document_id,
            status,
            total_pages=total_pages,
            total_chunks=total_chunks,
            error_message=error_message,
            db_path=db_path,
        )

    def delete_doc(document_id):
        return real_delete_document(document_id, db_path=db_path)

    def save_doc_chunks(document_id, chunks):
        return real_save_chunks(document_id, chunks, db_path=db_path)

    def get_doc_chunks(document_id):
        return real_get_chunks_for_document(document_id, db_path=db_path)

    def delete_doc_chunks(document_id):
        return real_delete_chunks(document_id, db_path=db_path)

    def save_embeddings(document_id, embeddings, chunk_ids=None):
        return real_save_document_embeddings(
            document_id,
            embeddings,
            chunk_ids=chunk_ids,
            db_path=db_path,
            embedding_root=embedding_root,
        )

    def delete_embeddings(document_id):
        return real_delete_document_embeddings(
            document_id,
            embedding_root=embedding_root,
        )

    _doc_marker = {"next_text": "Default passage text."}

    def fake_extract_text(path):
        return [{"page_number": 1, "text": _doc_marker["next_text"]}]

    vector_store = VectorStore(dimension=DIMENSION)
    retrieval_service = RetrievalService(vector_store, _fake_embeddings)
    restoration_service = RestorationService(
        vector_store,
        retrieval_service,
        db_path=db_path,
        list_documents=real_list_documents,
        get_chunks_for_document=real_get_chunks_for_document,
        embedding_root=embedding_root,
    )

    monkeypatch.setattr(main_module, "DATABASE_PATH", db_path)
    monkeypatch.setattr(main_module, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(main_module, "initialize_database", init_db)
    monkeypatch.setattr(main_module, "register_document", register_doc)
    monkeypatch.setattr(main_module, "get_document", get_doc)
    monkeypatch.setattr(main_module, "list_documents", list_docs)
    monkeypatch.setattr(main_module, "update_document_status", update_status)
    monkeypatch.setattr(main_module, "delete_document", delete_doc)
    monkeypatch.setattr(main_module, "save_chunks", save_doc_chunks)
    monkeypatch.setattr(main_module, "get_chunks_for_document", get_doc_chunks)
    monkeypatch.setattr(main_module, "delete_chunks", delete_doc_chunks)
    monkeypatch.setattr(main_module, "save_document_embeddings", save_embeddings)
    monkeypatch.setattr(main_module, "delete_document_embeddings", delete_embeddings)
    monkeypatch.setattr(main_module, "extract_text", fake_extract_text)
    monkeypatch.setattr(main_module, "generate_embeddings", _fake_embeddings)
    monkeypatch.setattr(main_module, "vector_store", vector_store)
    monkeypatch.setattr(main_module, "retrieval_service", retrieval_service)
    monkeypatch.setattr(main_module, "restoration_service", restoration_service)

    return {
        "tmp_path": tmp_path,
        "db_path": db_path,
        "upload_root": upload_root,
        "embedding_root": embedding_root,
        "marker": _doc_marker,
    }


def _upload_pdf(client: TestClient, filename: str) -> str:
    payload = f"%PDF-1.4 test {filename}".encode("utf-8")
    response = client.post(
        "/upload-pdf",
        files={"file": (filename, payload, "application/pdf")},
    )
    assert response.status_code == 200, response.text
    return response.json()["document_id"]


def test_upload_list_delete_removes_db_chunks_files_and_keeps_other_searchable(
    isolated_env,
    caplog,
):
    db_path = isolated_env["db_path"]
    upload_root = isolated_env["upload_root"]
    embedding_root = isolated_env["embedding_root"]
    marker = isolated_env["marker"]
    tmp_path_str = str(isolated_env["tmp_path"])

    with TestClient(main_module.app) as client:
        marker["next_text"] = "Alpha secret passage about automata."
        alpha_id = _upload_pdf(client, "alpha.pdf")
        marker["next_text"] = "Beta passage about retrieval systems."
        beta_id = _upload_pdf(client, "beta.pdf")

        listed = client.get("/documents")
        assert listed.status_code == 200
        listed_ids = {item["document_id"] for item in listed.json()["documents"]}
        assert listed_ids == {alpha_id, beta_id}

        assert (upload_root / f"{alpha_id}.pdf").is_file()
        assert (embedding_root / f"{alpha_id}.npy").is_file()
        assert (embedding_root / f"{alpha_id}.json").is_file()
        assert len(real_get_chunks_for_document(alpha_id, db_path=db_path)) > 0

        caplog.clear()
        with caplog.at_level(logging.INFO, logger=main_module.logger.name):
            delete_response = client.delete(f"/documents/{alpha_id}")

        assert delete_response.status_code == 200
        assert delete_response.json() == {
            "document_id": alpha_id,
            "status": "deleted",
        }

        messages = [
            record.getMessage()
            for record in caplog.records
            if record.levelno == logging.INFO
        ]
        assert any(
            f"DELETE request received for document_id={alpha_id}" in m
            for m in messages
        )
        assert any(
            f"DELETE lookup result for document_id={alpha_id}: found=True status=completed" in m
            for m in messages
        )
        assert any(
            f"DELETE database record removed for document_id={alpha_id}" in m
            for m in messages
        )
        assert any(
            f"DELETE index restoration completed for document_id={alpha_id}:" in m
            for m in messages
        )
        assert any(
            f"DELETE file cleanup completed for document_id={alpha_id}:" in m
            for m in messages
        )
        assert any(
            f"DELETE completed successfully for document_id={alpha_id}" in m
            for m in messages
        )
        for message in messages:
            assert tmp_path_str not in message
            assert "Alpha secret passage" not in message

        assert real_get_document(alpha_id, db_path=db_path) is None
        assert real_get_chunks_for_document(alpha_id, db_path=db_path) == []
        assert not (upload_root / f"{alpha_id}.pdf").exists()
        assert not (embedding_root / f"{alpha_id}.npy").exists()
        assert not (embedding_root / f"{alpha_id}.json").exists()

        remaining = client.get("/documents")
        assert remaining.status_code == 200
        assert [item["document_id"] for item in remaining.json()["documents"]] == [
            beta_id
        ]
        assert (upload_root / f"{beta_id}.pdf").is_file()
        assert (embedding_root / f"{beta_id}.npy").is_file()
        assert (embedding_root / f"{beta_id}.json").is_file()

        search = client.post(
            "/search",
            json={"question": "beta retrieval systems", "top_k": 5},
        )
        assert search.status_code == 200
        results = search.json()["results"]
        assert results
        assert all(
            result["chunk"]["document_id"] == beta_id for result in results
        )


def test_repeated_delete_returns_404_and_logs_lookup(isolated_env, caplog):
    with TestClient(main_module.app) as client:
        doc_id = _upload_pdf(client, "once.pdf")

        first = client.delete(f"/documents/{doc_id}")
        assert first.status_code == 200

        caplog.clear()
        with caplog.at_level(logging.INFO, logger=main_module.logger.name):
            second = client.delete(f"/documents/{doc_id}")

        assert second.status_code == 404
        assert second.json() == {"detail": "Document not found."}
        messages = [record.getMessage() for record in caplog.records]
        assert any(
            f"DELETE request received for document_id={doc_id}" in m
            for m in messages
        )
        assert any(
            f"DELETE lookup result for document_id={doc_id}: found=False" in m
            for m in messages
        )


def test_concurrent_delete_is_deterministic(isolated_env):
    db_path = isolated_env["db_path"]
    upload_root = isolated_env["upload_root"]
    embedding_root = isolated_env["embedding_root"]

    with TestClient(main_module.app) as client:
        doc_id = _upload_pdf(client, "concurrent.pdf")
        barrier = threading.Barrier(3)

        def send_delete():
            barrier.wait(timeout=5)
            return client.delete(f"/documents/{doc_id}")

        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(send_delete) for _ in range(3)]
            responses = [future.result(timeout=10) for future in futures]

        statuses = sorted(response.status_code for response in responses)
        assert statuses == [200, 404, 404]

        successes = [r for r in responses if r.status_code == 200]
        assert successes[0].json() == {
            "document_id": doc_id,
            "status": "deleted",
        }
        for missing in (r for r in responses if r.status_code == 404):
            assert missing.json() == {"detail": "Document not found."}

        assert real_get_document(doc_id, db_path=db_path) is None
        assert real_get_chunks_for_document(doc_id, db_path=db_path) == []
        assert not (upload_root / f"{doc_id}.pdf").exists()
        assert not (embedding_root / f"{doc_id}.npy").exists()
        assert not (embedding_root / f"{doc_id}.json").exists()


def test_delete_race_after_lookup_returns_404(isolated_env, monkeypatch, caplog):
    db_path = isolated_env["db_path"]
    upload_root = isolated_env["upload_root"]
    embedding_root = isolated_env["embedding_root"]
    restore_calls = []

    with TestClient(main_module.app) as client:
        doc_id = _upload_pdf(client, "race.pdf")

        def delete_externally_and_return_false(target_id):
            real_delete_document(target_id, db_path=db_path)
            return False

        monkeypatch.setattr(
            main_module,
            "delete_document",
            delete_externally_and_return_false,
        )
        monkeypatch.setattr(
            main_module.restoration_service,
            "restore",
            lambda: restore_calls.append(True) or {
                "restored_documents": 0,
                "skipped_documents": 0,
            },
        )

        caplog.clear()
        with caplog.at_level(logging.INFO, logger=main_module.logger.name):
            response = client.delete(f"/documents/{doc_id}")

        assert response.status_code == 404
        assert response.json() == {"detail": "Document not found."}
        assert restore_calls == []
        assert (upload_root / f"{doc_id}.pdf").is_file()
        assert (embedding_root / f"{doc_id}.npy").is_file()
        assert any(
            f"DELETE database record already absent for document_id={doc_id}"
            in record.getMessage()
            for record in caplog.records
        )
