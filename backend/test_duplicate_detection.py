"""Tests for SHA-256 content-based duplicate PDF detection across storage, upload, and comparison."""

from __future__ import annotations

import hashlib
import json
import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

import backend.main as main_module
from backend.database import get_connection, initialize_database
from backend.document_manager import (
    backfill_document_hashes,
    compute_file_sha256,
    find_duplicate_document_groups,
    get_chunks_for_document,
    get_document,
    get_document_by_content_hash,
    list_documents,
    register_document,
    save_chunks,
    update_document_status,
)
from backend.embedding_storage import save_document_embeddings
from backend.paper_comparison_service import (
    ComparisonValidationError,
    PaperComparisonService,
)
from backend.restoration_service import RestorationService
from backend.retrieval_service import RetrievalService
from backend.vector_store import VectorStore


PDF_CONTENT_A = b"%PDF-1.4\n% Paper A unique bytes\n%%EOF\n"
PDF_CONTENT_B = b"%PDF-1.4\n% Paper B different bytes\n%%EOF\n"


@pytest.fixture
def isolated_dedup_env(monkeypatch, tmp_path):
    db_path = tmp_path / "test.db"
    upload_root = tmp_path / "uploads"
    embedding_root = tmp_path / "embeddings"
    upload_root.mkdir(parents=True, exist_ok=True)
    embedding_root.mkdir(parents=True, exist_ok=True)
    initialize_database(db_path)

    store = VectorStore(dimension=384)

    def fake_embed(texts):
        return np.ones((len(texts), 384), dtype=np.float32)

    retrieval = RetrievalService(store, fake_embed)
    restoration = RestorationService(
        store,
        retrieval,
        db_path=db_path,
        list_documents=list_documents,
        get_chunks_for_document=get_chunks_for_document,
        embedding_root=embedding_root,
    )

    monkeypatch.setattr(main_module, "DATABASE_PATH", db_path)
    monkeypatch.setattr(main_module, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(main_module, "DEFAULT_EMBEDDING_ROOT", embedding_root)
    monkeypatch.setattr(main_module, "vector_store", store)
    monkeypatch.setattr(main_module, "retrieval_service", retrieval)
    monkeypatch.setattr(main_module, "restoration_service", restoration)
    monkeypatch.setattr(main_module, "rate_limiter", main_module.SlidingWindowRateLimiter(enabled=False))
    monkeypatch.setattr(main_module, "initialize_database", lambda: initialize_database(db_path))
    monkeypatch.setattr(
        main_module,
        "register_document",
        lambda **kwargs: register_document(db_path=db_path, **kwargs),
    )
    monkeypatch.setattr(
        main_module,
        "get_document",
        lambda doc_id: get_document(doc_id, db_path=db_path),
    )
    monkeypatch.setattr(
        main_module,
        "list_documents",
        lambda: list_documents(db_path=db_path),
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
        "update_document_status",
        lambda **kwargs: update_document_status(db_path=db_path, **kwargs),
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
    monkeypatch.setattr(main_module, "generate_embeddings", fake_embed)
    monkeypatch.setattr(
        main_module,
        "extract_text",
        lambda path: [{"page_number": 1, "text": f"Text extracted from {path}"}],
    )
    monkeypatch.setattr(
        main_module,
        "chunk_pages",
        lambda pages, document_name: [
            {
                "document_name": document_name,
                "page_number": 1,
                "chunk_index": 0,
                "text": f"Chunk text for {document_name}",
            }
        ],
    )

    class FakeLLM:
        def generate(self, prompt: str) -> str:
            if "You are analyzing a single research paper (" in prompt:
                label = prompt.split("You are analyzing a single research paper (", 1)[1].split(":", 1)[0].strip()
                sid = f"{label}-S1"
                return json.dumps(
                    {
                        "summary": {"text": f"Summary {label} [{sid}].", "source_ids": [sid]},
                        "research_problem": {"text": "Not found in provided passages.", "source_ids": []},
                        "methodology": {"text": "Not found in provided passages.", "source_ids": []},
                        "algorithms_techniques": {"text": "Not found in provided passages.", "source_ids": []},
                        "datasets": {"text": "Not found in provided passages.", "source_ids": []},
                        "experimental_setup": {"text": "Not found in provided passages.", "source_ids": []},
                        "results_findings": {"text": "Not found in provided passages.", "source_ids": []},
                        "limitations": {"text": "Not found in provided passages.", "source_ids": []},
                        "future_work": {"text": "Not found in provided passages.", "source_ids": []},
                    }
                )
            return json.dumps(
                {
                    "similarities": [],
                    "differences": [],
                    "conflicts": [],
                    "research_gaps": [],
                    "future_opportunities": [],
                }
            )

    monkeypatch.setattr(main_module, "llm_client", FakeLLM())
    return db_path, upload_root, embedding_root, store


def test_uploading_same_pdf_twice_returns_existing_document(isolated_dedup_env):
    db_path, upload_root, _, _ = isolated_dedup_env
    expected_hash = hashlib.sha256(PDF_CONTENT_A).hexdigest()

    with TestClient(main_module.app) as client:
        first = client.post(
            "/upload-pdf",
            files={"file": ("paper.pdf", PDF_CONTENT_A, "application/pdf")},
        )
        second = client.post(
            "/upload-pdf",
            files={"file": ("paper.pdf", PDF_CONTENT_A, "application/pdf")},
        )

    assert first.status_code == 200
    assert first.json()["duplicate"] is False
    assert first.json()["content_hash"] == expected_hash

    assert second.status_code == 200
    assert second.json()["duplicate"] is True
    assert second.json()["document_id"] == first.json()["document_id"]
    assert second.json()["content_hash"] == expected_hash
    assert len(list_documents(db_path)) == 1
    assert len(list(upload_root.glob("*.pdf"))) == 1


def test_uploading_identical_content_under_different_filename_deduped(isolated_dedup_env):
    db_path, upload_root, _, _ = isolated_dedup_env

    with TestClient(main_module.app) as client:
        first = client.post(
            "/upload-pdf",
            files={"file": ("original.pdf", PDF_CONTENT_A, "application/pdf")},
        )
        second = client.post(
            "/upload-pdf",
            files={"file": ("renamed_copy.pdf", PDF_CONTENT_A, "application/pdf")},
        )

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["duplicate"] is True
    assert second.json()["document_id"] == first.json()["document_id"]
    assert second.json()["filename"] == "original.pdf"
    assert second.json()["uploaded_filename"] == "renamed_copy.pdf"
    assert len(list_documents(db_path)) == 1
    assert len(list(upload_root.glob("*.pdf"))) == 1


def test_uploading_same_filename_with_different_content_allowed(isolated_dedup_env):
    db_path, upload_root, _, _ = isolated_dedup_env

    with TestClient(main_module.app) as client:
        first = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_CONTENT_A, "application/pdf")},
        )
        second = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_CONTENT_B, "application/pdf")},
        )
        docs_res = client.get("/documents")

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["duplicate"] is False
    assert second.json()["duplicate"] is False
    assert first.json()["document_id"] != second.json()["document_id"]
    assert first.json()["content_hash"] != second.json()["content_hash"]
    assert len(list_documents(db_path)) == 2
    assert len(list(upload_root.glob("*.pdf"))) == 2
    assert docs_res.json()["duplicate_groups"] == []


def test_comparison_rejects_same_document_id_and_identical_content_hashes(isolated_dedup_env):
    db_path, upload_root, _, store = isolated_dedup_env
    shared_hash = hashlib.sha256(PDF_CONTENT_A).hexdigest()

    # Simulate legacy duplicate records already in SQLite.
    for doc_id, fname in (("legacy-1", "self-rag.pdf"), ("legacy-2", "self-rag.pdf")):
        (upload_root / f"{doc_id}.pdf").write_bytes(PDF_CONTENT_A)
        register_document(doc_id, fname, f"{doc_id}.pdf", status="completed", db_path=db_path, content_hash=shared_hash)
        save_chunks(doc_id, [{"document_name": fname, "page_number": 1, "chunk_index": 0, "text": "Self-RAG text"}], db_path=db_path)

    with TestClient(main_module.app) as client:
        same_id = client.post(
            "/paper-comparison/compare",
            json={"document_ids": ["legacy-1", "legacy-1"]},
        )
        same_hash = client.post(
            "/paper-comparison/compare",
            json={"document_ids": ["legacy-1", "legacy-2"]},
        )

    assert same_id.status_code == 400
    assert "Duplicate" in same_id.json()["detail"]
    assert same_hash.status_code == 400
    assert "identical content" in same_hash.json()["detail"]


def test_legacy_database_without_content_hash_migrates_and_backfills(tmp_path):
    legacy_db = tmp_path / "legacy.db"
    upload_root = tmp_path / "uploads"
    upload_root.mkdir()

    # Create pre-migration schema without content_hash column.
    con = sqlite3.connect(legacy_db)
    con.execute(
        """
        CREATE TABLE documents (
            document_id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            stored_filename TEXT NOT NULL UNIQUE,
            total_pages INTEGER DEFAULT 0,
            total_chunks INTEGER DEFAULT 0,
            status TEXT NOT NULL,
            uploaded_at TEXT NOT NULL,
            error_message TEXT
        )
        """
    )
    con.execute(
        "INSERT INTO documents VALUES ('d1', 'a.pdf', 'd1.pdf', 1, 1, 'completed', '2026-01-01T00:00:00+00:00', NULL)"
    )
    con.execute(
        "INSERT INTO documents VALUES ('d2', 'a_copy.pdf', 'd2.pdf', 1, 1, 'completed', '2026-01-02T00:00:00+00:00', NULL)"
    )
    con.execute(
        "INSERT INTO documents VALUES ('d3', 'b.pdf', 'd3.pdf', 1, 1, 'completed', '2026-01-03T00:00:00+00:00', NULL)"
    )
    con.commit()
    con.close()

    (upload_root / "d1.pdf").write_bytes(PDF_CONTENT_A)
    (upload_root / "d2.pdf").write_bytes(PDF_CONTENT_A)
    (upload_root / "d3.pdf").write_bytes(PDF_CONTENT_B)

    initialize_database(legacy_db)
    report = backfill_document_hashes(upload_root, db_path=legacy_db)

    assert report["updated"] == 3
    assert report["skipped_missing"] == 0
    assert len(report["duplicate_groups"]) == 1
    assert set(report["duplicate_groups"][0]["document_ids"]) == {"d1", "d2"}
    # Zero records deleted.
    assert len(list_documents(legacy_db)) == 3
    assert compute_file_sha256(upload_root / "d1.pdf") == get_document("d1", legacy_db)["content_hash"]


def test_comparison_lazy_hash_resolution_for_legacy_rows_without_stored_hash(tmp_path):
    upload_root = tmp_path / "uploads"
    upload_root.mkdir()
    (upload_root / "old-1.pdf").write_bytes(PDF_CONTENT_A)
    (upload_root / "old-2.pdf").write_bytes(PDF_CONTENT_A)

    docs = {
        "old-1": {"document_id": "old-1", "filename": "a.pdf", "stored_filename": "old-1.pdf", "status": "completed", "content_hash": None},
        "old-2": {"document_id": "old-2", "filename": "b.pdf", "stored_filename": "old-2.pdf", "status": "completed", "content_hash": None},
    }
    svc = PaperComparisonService(
        get_document=lambda did: docs.get(did),
        get_chunks_for_document=lambda did: [{"document_name": "a.pdf", "page_number": 1, "chunk_index": 0, "text": "x"}],
        vector_store_getter=lambda: None,
        embedding_function=None,
        llm_client_getter=lambda: type("L", (), {"generate": lambda self, p: "{}"})(),
        resolve_content_hash=lambda doc: compute_file_sha256(upload_root / doc["stored_filename"]),
    )

    with pytest.raises(ComparisonValidationError, match="identical content"):
        svc.compare_papers(["old-1", "old-2"])


def test_normal_upload_comparison_and_persistence_after_restart(isolated_dedup_env):
    db_path, _, _, store = isolated_dedup_env

    with TestClient(main_module.app) as client:
        r1 = client.post("/upload-pdf", files={"file": ("p1.pdf", PDF_CONTENT_A, "application/pdf")})
        r2 = client.post("/upload-pdf", files={"file": ("p2.pdf", PDF_CONTENT_B, "application/pdf")})
        cmp_res = client.post(
            "/paper-comparison/compare",
            json={"document_ids": [r1.json()["document_id"], r2.json()["document_id"]]},
        )

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert cmp_res.status_code == 200
    assert cmp_res.json()["comparison_config"]["selected_count"] == 2

    # Simulate restart by clearing in-memory store and restoring from SQLite + disk.
    store.chunks = []
    store.embeddings = np.empty((0, 384), dtype=np.float32)
    with TestClient(main_module.app) as restarted_client:
        docs_res = restarted_client.get("/documents")

    assert docs_res.status_code == 200
    docs = docs_res.json()["documents"]
    assert len(docs) == 2
    assert {d["content_hash"] for d in docs} == {
        hashlib.sha256(PDF_CONTENT_A).hexdigest(),
        hashlib.sha256(PDF_CONTENT_B).hexdigest(),
    }
    assert find_duplicate_document_groups(db_path) == []
    assert get_document_by_content_hash(hashlib.sha256(PDF_CONTENT_A).hexdigest(), db_path=db_path) is not None
