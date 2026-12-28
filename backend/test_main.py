
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import backend.main as main_module
from backend.main import AnswerRequest, SearchRequest
from backend.llm_client import (
    OllamaHTTPError,
    OllamaResponseError,
    OllamaTimeoutError,
    OllamaUnavailableError,
)


class FakeRetrievalService:

    def __init__(self, results=None):
        self.results = results or []
        self.reranker = None
        self.reranked_calls = []

    def search(self, query, top_k=5, candidate_k=None):
        return self.results

    def reranked_search(
        self,
        query,
        top_k=5,
        candidate_k=None,
        reranker_batch_size=8,
    ):
        self.reranked_calls.append((query, top_k, candidate_k))
        return self.results


class FakeAnswerService:

    def __init__(self, result=None, error=None):
        self.result = result or {
            "answer": "DPR uses dense representations.",
            "citations": [
                {
                    "source_id": "S1",
                    "document_name": "paper.pdf",
                    "document_id": "doc-1",
                    "page_number": 1,
                    "chunk_index": 0,
                }
            ],
        }
        self.error = error
        self.calls = []

    def generate_answer(self, question, retrieved_results):
        self.calls.append((question, retrieved_results))
        if self.error is not None:
            raise self.error
        return self.result


@pytest.fixture
def isolated_main_state(monkeypatch):
    vector_store = type("FakeVectorStore", (), {"chunks": []})()
    retrieval_service = FakeRetrievalService()
    answer_service = FakeAnswerService()

    monkeypatch.setattr(main_module, "vector_store", vector_store)
    monkeypatch.setattr(main_module, "retrieval_service", retrieval_service)
    monkeypatch.setattr(main_module, "answer_service", answer_service)

    return vector_store, retrieval_service, answer_service


def test_empty_store_returns_existing_error(isolated_main_state):
    _, _, _ = isolated_main_state

    with TestClient(main_module.app) as client:
        response = client.post("/search", json={"question": "What is DPR?"})

    assert response.status_code == 400
    assert response.json()["detail"] == "Upload a PDF before searching."


def test_populated_store_preserves_search_response_structure(
    isolated_main_state,
):
    vector_store, retrieval_service, _ = isolated_main_state
    vector_store.chunks = [{"text": "Indexed chunk"}]
    retrieval_service.results = [
        {
            "score": 0.75,
            "chunk": {
                "document_name": "paper.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "text": "Indexed chunk",
            },
        }
    ]

    with TestClient(main_module.app) as client:
        response = client.post(
            "/search",
            json={"question": "What is DPR?", "top_k": 3},
        )

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"question", "retrieval_method", "results"}
    assert body["question"] == "What is DPR?"
    assert body["retrieval_method"] == "hybrid"
    assert body["results"] == retrieval_service.results


def test_answer_empty_question(isolated_main_state):
    vector_store, _, _ = isolated_main_state
    vector_store.chunks = [{"text": "Indexed"}]

    with TestClient(main_module.app) as client:
        response = client.post("/answer", json={"question": "   "})

    assert response.status_code == 400
    assert response.json()["detail"] == "Please enter a question."


def test_answer_empty_store(isolated_main_state):
    _, _, _ = isolated_main_state

    with TestClient(main_module.app) as client:
        response = client.post("/answer", json={"question": "What is DPR?"})

    assert response.status_code == 400
    assert response.json()["detail"] == "Upload a PDF before searching."


def test_answer_uses_hybrid_when_no_reranker(isolated_main_state):
    vector_store, retrieval_service, answer_service = isolated_main_state
    vector_store.chunks = [{"text": "Indexed"}]
    retrieval_service.results = [{"chunk": {"text": "Candidate"}}]

    with TestClient(main_module.app) as client:
        response = client.post(
            "/answer",
            json={"question": "What is DPR?", "top_k": 5},
        )

    assert response.status_code == 200
    assert answer_service.calls[0][1] == retrieval_service.results
    assert retrieval_service.reranked_calls == []


def test_answer_uses_reranked_search_when_configured(isolated_main_state):
    vector_store, retrieval_service, answer_service = isolated_main_state
    vector_store.chunks = [{"text": "Indexed"}]
    retrieval_service.reranker = object()
    retrieval_service.results = [{"chunk": {"text": "Reranked candidate"}}]

    with TestClient(main_module.app) as client:
        response = client.post(
            "/answer",
            json={"question": "What is DPR?", "top_k": 3},
        )

    assert response.status_code == 200
    assert retrieval_service.reranked_calls == [("What is DPR?", 3, 20)]
    assert answer_service.calls[0][1] == retrieval_service.results


def test_answer_requests_at_least_default_candidate_k(
    isolated_main_state,
):
    vector_store, retrieval_service, _ = isolated_main_state
    vector_store.chunks = [{"text": "Indexed"}]
    retrieval_service.reranker = object()

    with TestClient(main_module.app) as client:
        response = client.post(
            "/answer",
            json={
                "question": "What are reflection tokens?",
                "top_k": 5,
            },
        )

    assert response.status_code == 200
    assert retrieval_service.reranked_calls == [
        ("What are reflection tokens?", 5, main_module.DEFAULT_CANDIDATE_K)
    ]


def test_answer_successful_response(isolated_main_state):
    vector_store, retrieval_service, _ = isolated_main_state
    vector_store.chunks = [{"text": "Indexed"}]
    retrieval_service.results = [{"chunk": {"text": "Candidate"}}]

    with TestClient(main_module.app) as client:
        response = client.post("/answer", json={"question": "What is DPR?"})

    assert response.status_code == 200
    assert "answer" in response.json()
    assert "citations" in response.json()


def test_answer_insufficient_evidence(isolated_main_state):
    vector_store, retrieval_service, answer_service = isolated_main_state
    vector_store.chunks = [{"text": "Indexed"}]
    retrieval_service.results = [{"chunk": {"text": "Candidate"}}]
    answer_service.result = {
        "answer": "Insufficient evidence",
        "citations": [],
    }

    with TestClient(main_module.app) as client:
        response = client.post("/answer", json={"question": "Unknown?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Insufficient evidence",
        "citations": [],
    }


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (OllamaUnavailableError("offline"), 503),
        (OllamaTimeoutError("timeout"), 504),
        (OllamaHTTPError("bad status"), 502),
        (OllamaResponseError("bad response"), 502),
    ],
)
def test_answer_ollama_errors(isolated_main_state, error, status):
    vector_store, retrieval_service, answer_service = isolated_main_state
    vector_store.chunks = [{"text": "Indexed"}]
    retrieval_service.results = [{"chunk": {"text": "Candidate"}}]
    answer_service.error = error

    with TestClient(main_module.app) as client:
        response = client.post("/answer", json={"question": "What is DPR?"})

    assert response.status_code == status


def test_answer_reranker_failure(isolated_main_state):
    vector_store, retrieval_service, answer_service = isolated_main_state
    vector_store.chunks = [{"text": "Indexed"}]
    retrieval_service.reranker = object()

    def reranker_failure(*args, **kwargs):
        raise RuntimeError("reranker failed")

    retrieval_service.reranked_search = reranker_failure

    with TestClient(main_module.app) as client:
        response = client.post("/answer", json={"question": "What is DPR?"})

    assert response.status_code == 500
    assert answer_service.calls == []


def test_upload_persists_chunks_embeddings_and_completes(
    isolated_main_state,
    monkeypatch,
    tmp_path,
):
    vector_store, retrieval_service, _ = isolated_main_state
    vector_store.chunks = []
    vector_store.embeddings = None
    vector_store.add_chunks = lambda chunks, embeddings: setattr(
        vector_store,
        "chunks",
        list(chunks),
    )
    retrieval_service.refresh = lambda: None

    statuses = []
    upload_root = tmp_path / "uploads"
    monkeypatch.setattr(main_module, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(
        main_module,
        "register_document",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(
        main_module,
        "get_document_by_content_hash",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        main_module,
        "extract_text",
        lambda path: [{"page_number": 1, "text": "Page text"}],
    )
    monkeypatch.setattr(
        main_module,
        "chunk_pages",
        lambda pages, document_name: [
            {
                "document_name": document_name,
                "page_number": 1,
                "chunk_index": 0,
                "text": "Chunk text",
            }
        ],
    )
    monkeypatch.setattr(
        main_module,
        "generate_embeddings",
        lambda texts: __import__("numpy").ones(
            (len(texts), 384),
            dtype="float32",
        ),
    )
    monkeypatch.setattr(
        main_module,
        "save_chunks",
        lambda document_id, chunks: None,
    )

    def fake_get_chunks(document_id):
        return [
            {
                "chunk_id": "stable-chunk-id",
                "document_id": document_id,
                "document_name": "paper.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "text": "Chunk text",
            }
        ]

    monkeypatch.setattr(
        main_module,
        "get_chunks_for_document",
        fake_get_chunks,
    )

    persistent_saves = []
    monkeypatch.setattr(
        main_module,
        "save_document_embeddings",
        lambda document_id, embeddings, chunk_ids=None: persistent_saves.append(
            (document_id, embeddings.shape, chunk_ids)
        ),
    )
    monkeypatch.setattr(
        main_module,
        "update_document_status",
        lambda **kwargs: statuses.append(kwargs),
    )

    with TestClient(main_module.app) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("paper.pdf", b"%PDF-test", "application/pdf")},
        )

    assert response.status_code == 200
    document_id = response.json()["document_id"]
    saved_pdf = upload_root / f"{document_id}.pdf"
    assert saved_pdf.is_file()
    assert saved_pdf.read_bytes() == b"%PDF-test"
    assert persistent_saves
    assert persistent_saves[0][1] == (1, 384)
    assert persistent_saves[0][2] == ["stable-chunk-id"]
    assert statuses[-1]["status"] == "completed"


def test_upload_persistence_failure_does_not_complete(
    isolated_main_state,
    monkeypatch,
    tmp_path,
):
    vector_store, retrieval_service, _ = isolated_main_state
    vector_store.chunks = []
    vector_store.add_chunks = lambda chunks, embeddings: None
    retrieval_service.refresh = lambda: None

    statuses = []
    upload_root = tmp_path / "uploads"
    monkeypatch.setattr(main_module, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(
        main_module,
        "register_document",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(
        main_module,
        "get_document_by_content_hash",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        main_module,
        "extract_text",
        lambda path: [{"page_number": 1, "text": "Page text"}],
    )
    monkeypatch.setattr(
        main_module,
        "chunk_pages",
        lambda pages, document_name: [
            {
                "document_name": document_name,
                "page_number": 1,
                "chunk_index": 0,
                "text": "Chunk text",
            }
        ],
    )
    monkeypatch.setattr(
        main_module,
        "generate_embeddings",
        lambda texts: __import__("numpy").ones(
            (len(texts), 384),
            dtype="float32",
        ),
    )
    monkeypatch.setattr(
        main_module,
        "save_chunks",
        lambda document_id, chunks: None,
    )
    monkeypatch.setattr(
        main_module,
        "get_chunks_for_document",
        lambda document_id: [
            {
                "chunk_id": "stable-chunk-id",
                "document_id": document_id,
                "document_name": "paper.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "text": "Chunk text",
            }
        ],
    )
    monkeypatch.setattr(
        main_module,
        "save_document_embeddings",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("persistent embedding failure")
        ),
    )
    monkeypatch.setattr(
        main_module,
        "delete_document_embeddings",
        lambda document_id: True,
    )
    monkeypatch.setattr(
        main_module,
        "delete_chunks",
        lambda document_id: 1,
    )
    monkeypatch.setattr(
        main_module,
        "update_document_status",
        lambda **kwargs: statuses.append(kwargs),
    )

    with TestClient(main_module.app) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("paper.pdf", b"%PDF-test", "application/pdf")},
        )

    assert response.status_code == 500
    assert statuses[-1]["status"] == "failed"
    assert all(status.get("status") != "completed" for status in statuses)
    assert upload_root.is_dir()
    assert list(upload_root.iterdir()) == []


@pytest.mark.parametrize("value", [True, False])
def test_answer_request_rejects_boolean_top_k(value):
    with pytest.raises(ValidationError):
        AnswerRequest(question="Question", top_k=value)


@pytest.mark.parametrize("value", [1, 20])
def test_answer_request_accepts_boundary_top_k(value):
    request = AnswerRequest(question="Question", top_k=value)
    assert request.top_k == value


@pytest.mark.parametrize("value", [0, 21])
def test_answer_request_rejects_out_of_range_top_k(value):
    with pytest.raises(ValidationError):
        AnswerRequest(question="Question", top_k=value)


def test_search_request_boolean_behavior_is_unchanged():
    assert SearchRequest(question="Question", top_k=True).top_k == 1


def test_optional_reranker_initialization_failure_retains_hybrid(
    isolated_main_state,
    monkeypatch,
):
    _, retrieval_service, _ = isolated_main_state

    def failing_reranker():
        raise RuntimeError("internal reranker path /secret")

    monkeypatch.setattr(main_module, "Reranker", failing_reranker)
    retrieval_service.reranker = object()

    main_module.initialize_optional_reranker()

    assert retrieval_service.reranker is None
    assert main_module.retrieval_service is retrieval_service


@pytest.mark.parametrize(
    ("error", "status", "detail"),
    [
        (
            OllamaUnavailableError("secret connection path"),
            503,
            "Ollama is unavailable.",
        ),
        (
            OllamaTimeoutError("secret timeout detail"),
            504,
            "Ollama request timed out.",
        ),
        (
            OllamaHTTPError("secret 401"),
            502,
            "Ollama generation failed.",
        ),
        (
            OllamaResponseError("secret parser detail"),
            502,
            "Ollama generation failed.",
        ),
    ],
)
def test_answer_ollama_errors_do_not_expose_internal_details(
    isolated_main_state,
    error,
    status,
    detail,
):
    vector_store, retrieval_service, answer_service = isolated_main_state
    vector_store.chunks = [{"text": "Indexed"}]
    retrieval_service.results = [{"chunk": {"text": "Candidate"}}]
    answer_service.error = error

    with TestClient(main_module.app) as client:
        response = client.post("/answer", json={"question": "What is DPR?"})

    assert response.status_code == status
    assert response.json()["detail"] == detail


def test_answer_unexpected_error_uses_fixed_safe_detail(isolated_main_state):
    vector_store, retrieval_service, answer_service = isolated_main_state
    vector_store.chunks = [{"text": "Indexed"}]
    retrieval_service.results = [{"chunk": {"text": "Candidate"}}]
    answer_service.error = RuntimeError("secret /internal/path")

    with TestClient(main_module.app) as client:
        response = client.post("/answer", json={"question": "What is DPR?"})

    assert response.status_code == 500
    assert response.json()["detail"] == "Answer generation failed."


def test_delete_document_success(monkeypatch, tmp_path):
    upload_root = tmp_path / "uploads"
    upload_root.mkdir()
    stored_filename = "doc-001.pdf"
    (upload_root / stored_filename).write_bytes(b"%PDF")

    monkeypatch.setattr(main_module, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(
        main_module,
        "get_document",
        lambda document_id: {
            "document_id": document_id,
            "stored_filename": stored_filename,
            "status": "completed",
        },
    )
    deleted = []
    monkeypatch.setattr(
        main_module,
        "delete_document_embeddings",
        lambda document_id: deleted.append(("embeddings", document_id)) or True,
    )
    monkeypatch.setattr(
        main_module,
        "delete_document",
        lambda document_id: deleted.append(("database", document_id)) or True,
    )
    monkeypatch.setattr(main_module, "list_documents", lambda: [])
    monkeypatch.setattr(
        main_module.restoration_service,
        "restore",
        lambda: {"restored_documents": 0, "skipped_documents": 0},
    )

    with TestClient(main_module.app) as client:
        response = client.delete("/documents/doc-001")

    assert response.status_code == 200
    assert response.json() == {
        "document_id": "doc-001",
        "status": "deleted",
    }
    assert deleted == [("database", "doc-001"), ("embeddings", "doc-001")]
    assert not (upload_root / stored_filename).exists()


def test_delete_document_missing(monkeypatch):
    monkeypatch.setattr(main_module, "get_document", lambda document_id: None)

    with TestClient(main_module.app) as client:
        response = client.delete("/documents/missing")

    assert response.status_code == 404


def test_delete_document_processing(monkeypatch):
    monkeypatch.setattr(
        main_module,
        "get_document",
        lambda document_id: {
            "document_id": document_id,
            "stored_filename": "doc-001.pdf",
            "status": "processing",
        },
    )

    with TestClient(main_module.app) as client:
        response = client.delete("/documents/doc-001")

    assert response.status_code == 409


@pytest.mark.parametrize(
    "stored_filename",
    ["../escape.pdf", "folder/file.pdf", r"folder\file.pdf", "document.txt", ".."],
)
def test_delete_document_invalid_filename(monkeypatch, stored_filename):
    monkeypatch.setattr(
        main_module,
        "get_document",
        lambda document_id: {
            "document_id": document_id,
            "stored_filename": stored_filename,
            "status": "completed",
        },
    )

    with TestClient(main_module.app) as client:
        response = client.delete("/documents/doc-001")

    assert response.status_code == 400


def test_delete_document_cleanup_failure(monkeypatch, tmp_path):
    upload_root = tmp_path / "uploads"
    upload_root.mkdir()
    stored_filename = "doc-001.pdf"
    (upload_root / stored_filename).write_bytes(b"%PDF")

    monkeypatch.setattr(main_module, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(
        main_module,
        "get_document",
        lambda document_id: {
            "document_id": document_id,
            "stored_filename": stored_filename,
            "status": "completed",
        },
    )

    monkeypatch.setattr(main_module, "delete_document", lambda document_id: True)
    monkeypatch.setattr(main_module, "list_documents", lambda: [])
    monkeypatch.setattr(
        main_module.restoration_service,
        "restore",
        lambda: {"restored_documents": 0, "skipped_documents": 0},
    )

    def fail_cleanup(document_id):
        raise RuntimeError("cleanup secret")

    monkeypatch.setattr(main_module, "delete_document_embeddings", fail_cleanup)

    with TestClient(main_module.app) as client:
        response = client.delete("/documents/doc-001")

    assert response.status_code == 500
    assert response.json()["detail"] == "Document deleted, but file cleanup failed."


def test_delete_document_preserves_other_document(monkeypatch, tmp_path):
    upload_root = tmp_path / "uploads"
    upload_root.mkdir()
    (upload_root / "doc-001.pdf").write_bytes(b"%PDF")
    (upload_root / "doc-002.pdf").write_bytes(b"%PDF")

    monkeypatch.setattr(main_module, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(
        main_module,
        "get_document",
        lambda document_id: {
            "document_id": document_id,
            "stored_filename": f"{document_id}.pdf",
            "status": "completed",
        },
    )
    monkeypatch.setattr(main_module, "delete_document_embeddings", lambda document_id: True)
    monkeypatch.setattr(main_module, "delete_document", lambda document_id: True)
    monkeypatch.setattr(
        main_module,
        "list_documents",
        lambda: [{
            "document_id": "doc-002",
            "status": "completed",
        }],
    )
    monkeypatch.setattr(
        main_module.restoration_service,
        "restore",
        lambda: {"restored_documents": 1, "skipped_documents": 0},
    )

    with TestClient(main_module.app) as client:
        response = client.delete("/documents/doc-001")

    assert response.status_code == 200
    assert (upload_root / "doc-002.pdf").exists()


def test_delete_document_database_failure_preserves_files(monkeypatch, tmp_path):
    upload_root = tmp_path / "uploads"
    upload_root.mkdir()
    pdf_path = upload_root / "doc-001.pdf"
    pdf_path.write_bytes(b"%PDF")

    monkeypatch.setattr(main_module, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(
        main_module,
        "get_document",
        lambda document_id: {
            "document_id": document_id,
            "stored_filename": "doc-001.pdf",
            "status": "completed",
        },
    )

    embedding_calls = []

    monkeypatch.setattr(
        main_module,
        "delete_document_embeddings",
        lambda document_id: embedding_calls.append(document_id),
    )

    def fail_database_delete(document_id):
        raise RuntimeError("Database failure")

    monkeypatch.setattr(
        main_module,
        "delete_document",
        fail_database_delete,
    )

    with TestClient(main_module.app) as client:
        response = client.delete("/documents/doc-001")

    assert response.status_code == 500
    assert pdf_path.exists()
    assert embedding_calls == []


def test_delete_document_restoration_failure_preserves_files(
    monkeypatch, tmp_path
):
    upload_root = tmp_path / "uploads"
    upload_root.mkdir()
    pdf_path = upload_root / "doc-001.pdf"
    pdf_path.write_bytes(b"%PDF")

    monkeypatch.setattr(main_module, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(
        main_module,
        "get_document",
        lambda document_id: {
            "document_id": document_id,
            "stored_filename": "doc-001.pdf",
            "status": "completed",
        },
    )

    database_calls = []
    embedding_calls = []

    monkeypatch.setattr(
        main_module,
        "delete_document",
        lambda document_id: database_calls.append(document_id) or True,
    )
    monkeypatch.setattr(
        main_module,
        "delete_document_embeddings",
        lambda document_id: embedding_calls.append(document_id),
    )
    monkeypatch.setattr(main_module, "list_documents", lambda: [])

    def fail_restoration():
        raise RuntimeError("Restoration failure")

    with TestClient(main_module.app) as client:
        monkeypatch.setattr(
            main_module.restoration_service,
            "restore",
            fail_restoration,
        )
        response = client.delete("/documents/doc-001")

    assert response.status_code == 500
    assert pdf_path.exists()
    assert database_calls == ["doc-001"]
    assert embedding_calls == []


def test_startup_status_endpoint_reports_restoration_state(monkeypatch):
    monkeypatch.setattr(main_module.restoration_service, "restore", lambda: {
        "restored_documents": 2,
        "skipped_documents": 1,
    })
    monkeypatch.setattr(
        main_module.restoration_service,
        "last_skipped_documents",
        [{"document_id": "doc-bad", "reason": "missing embedding file"}],
        raising=False,
    )

    with TestClient(main_module.app) as client:
        response = client.get("/startup-status")

    assert response.status_code == 200
    assert response.json()["restored_documents"] == 2
    assert response.json()["skipped_documents"] == 1
    assert response.json()["corrupt_documents"] == [
        {"document_id": "doc-bad", "reason": "missing embedding file"}
    ]
