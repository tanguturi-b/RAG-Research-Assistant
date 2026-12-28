"""Tests for local ONNX optimizations, model downloader, and backend security."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import backend.config as config_module
import backend.download_models as download_models_module
import backend.embeddings as embeddings_module
import backend.main as main_module
from backend.reranker import Reranker


@pytest.fixture(autouse=True)
def reset_rate_limiter_and_upload_slots(monkeypatch):
    main_module.rate_limiter.reset()
    monkeypatch.setattr(main_module, "_active_uploads", 0)
    yield
    main_module.rate_limiter.reset()
    monkeypatch.setattr(main_module, "_active_uploads", 0)


def _isolate_app_state(monkeypatch, tmp_path: Path):
    upload_root = tmp_path / "uploads"
    upload_root.mkdir(parents=True, exist_ok=True)
    fake_store = type("FakeVectorStore", (), {"chunks": [{"text": "Hello"}]})()

    class FakeRetrieval:
        def __init__(self):
            self.reranker = object()

        def search(self, query, top_k=5, candidate_k=None):
            return [{"score": 1.0, "chunk": {"text": "Hello"}}]

        def reranked_search(self, query, top_k=5, candidate_k=None, reranker_batch_size=1):
            return [{"score": 1.0, "chunk": {"text": "Hello"}}]

        def refresh(self):
            return None

    fake_retrieval = FakeRetrieval()
    monkeypatch.setattr(main_module, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(main_module, "vector_store", fake_store)
    monkeypatch.setattr(main_module, "retrieval_service", fake_retrieval)
    monkeypatch.setattr(main_module, "initialize_database", lambda: None)
    monkeypatch.setattr(
        main_module.restoration_service,
        "restore",
        lambda: {"restored_documents": 1, "skipped_documents": 0},
    )
    return upload_root, fake_store, fake_retrieval


def test_onnx_session_options_configured_for_low_memory():
    opts = embeddings_module._build_session_options()
    assert opts.intra_op_num_threads == 1
    assert opts.inter_op_num_threads == 1
    assert opts.enable_cpu_mem_arena is False
    assert opts.enable_mem_pattern is False

    loaded_opts = embeddings_module.session.get_session_options()
    assert loaded_opts.intra_op_num_threads == 1
    assert loaded_opts.inter_op_num_threads == 1
    assert loaded_opts.enable_cpu_mem_arena is False
    assert loaded_opts.enable_mem_pattern is False


def test_generate_embeddings_uses_batch_size_4_and_float32(monkeypatch):
    seen_batch_sizes = []

    class FakeEncoding:
        ids = [101, 102]
        attention_mask = [1, 1]
        type_ids = [0, 0]

    class FakeTokenizer:
        def encode_batch(self, sentences):
            return [FakeEncoding() for _ in sentences]

    class FakeSession:
        def run(self, output_names, feeds):
            bsz = feeds["input_ids"].shape[0]
            seen_batch_sizes.append(bsz)
            return [np.ones((bsz, 2, 4), dtype=np.float32)]

    monkeypatch.setattr(embeddings_module, "tokenizer", FakeTokenizer())
    monkeypatch.setattr(embeddings_module, "session", FakeSession())

    result = embeddings_module.generate_embeddings([f"s{i}" for i in range(10)])

    assert seen_batch_sizes == [4, 4, 2]
    assert result.shape == (10, 4)
    assert result.dtype == np.float32
    assert config_module.EMBEDDING_BATCH_SIZE == 4


def test_reranker_default_batch_size_is_1():
    seen_batch_sizes = []

    class Meta:
        def __init__(self, name):
            self.name = name

    class FakeTokenizer:
        def enable_truncation(self, n):
            pass

        def enable_padding(self, length=None):
            pass

        def encode_batch(self, pairs):
            class Enc:
                ids = [101, 102]
                attention_mask = [1, 1]
                type_ids = [0, 0]

            return [Enc() for _ in pairs]

    class FakeSession:
        def get_inputs(self):
            return [Meta("input_ids"), Meta("attention_mask"), Meta("token_type_ids")]

        def get_outputs(self):
            return [Meta("logits")]

        def run(self, output_names, feeds):
            bsz = feeds["input_ids"].shape[0]
            seen_batch_sizes.append(bsz)
            return [np.array([[0.5]] * bsz, dtype=np.float32)]

    reranker = Reranker(session=FakeSession(), tokenizer=FakeTokenizer())
    candidates = [
        {
            "chunk": {"text": f"doc {i}", "page_number": 1, "chunk_index": i},
            "retriever_ranks": {"semantic": i + 1},
        }
        for i in range(3)
    ]
    ranked = reranker.rerank("query", candidates)

    assert seen_batch_sizes == [1, 1, 1]
    assert len(ranked) == 3
    # Verify shallow-copy immutability without mutating caller input.
    ranked[0]["chunk"]["text"] = "mutated"
    ranked[0]["retriever_ranks"]["semantic"] = 999
    assert all(c["chunk"]["text"] != "mutated" for c in candidates)
    assert all(c["retriever_ranks"]["semantic"] != 999 for c in candidates)


def test_health_and_startup_status_endpoints(monkeypatch, tmp_path):
    _isolate_app_state(monkeypatch, tmp_path)
    with TestClient(main_module.app) as client:
        health = client.get("/health")
        startup = client.get("/startup-status")

    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["restored_documents"] == 1
    assert body["indexed_chunks"] == 1
    assert body["reranker_available"] is True
    assert "ollama_model" in body

    assert startup.status_code == 200
    assert startup.json()["restored_documents"] == 1


def test_upload_rejects_non_pdf_magic_bytes(monkeypatch, tmp_path):
    upload_root, _, _ = _isolate_app_state(monkeypatch, tmp_path)

    with TestClient(main_module.app) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("fake.pdf", b"NOT_A_PDF_HEADER", "application/pdf")},
        )

    assert response.status_code == 400
    assert "PDF header" in response.json()["detail"]
    assert list(upload_root.iterdir()) == []


def test_upload_enforces_15mb_size_limit(monkeypatch, tmp_path):
    upload_root, _, _ = _isolate_app_state(monkeypatch, tmp_path)
    monkeypatch.setattr(main_module, "MAX_UPLOAD_SIZE_BYTES", 1024)
    monkeypatch.setattr(main_module, "MAX_UPLOAD_MB", 1)

    oversized = b"%PDF-1.4\n" + (b"A" * 2048)
    with TestClient(main_module.app) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("huge.pdf", oversized, "application/pdf")},
        )

    assert response.status_code == 413
    assert "maximum allowed size" in response.json()["detail"]
    assert list(upload_root.iterdir()) == []


def test_upload_concurrency_limit_returns_429(monkeypatch, tmp_path):
    _isolate_app_state(monkeypatch, tmp_path)
    monkeypatch.setattr(main_module, "MAX_CONCURRENT_UPLOADS", 1)
    monkeypatch.setattr(main_module, "_active_uploads", 1)

    with TestClient(main_module.app) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("paper.pdf", b"%PDF-1.4\nok", "application/pdf")},
        )

    assert response.status_code == 429
    assert "currently in progress" in response.json()["detail"]


def test_admin_token_protects_upload_and_delete(monkeypatch, tmp_path):
    _isolate_app_state(monkeypatch, tmp_path)
    monkeypatch.setattr(main_module, "ADMIN_TOKEN", "secret-token-123")
    monkeypatch.setattr(main_module, "get_document", lambda doc_id: None)

    with TestClient(main_module.app) as client:
        no_tok_upload = client.post(
            "/upload-pdf",
            files={"file": ("a.pdf", b"bad", "application/pdf")},
        )
        bad_tok_delete = client.delete(
            "/documents/missing",
            headers={"X-Admin-Token": "wrong"},
        )
        good_tok_delete = client.delete(
            "/documents/missing",
            headers={"Authorization": "Bearer secret-token-123"},
        )

    assert no_tok_upload.status_code == 401
    assert bad_tok_delete.status_code == 401
    # Passes auth, hits normal 404 lookup.
    assert good_tok_delete.status_code == 404


def test_rate_limiter_returns_429_with_retry_after(monkeypatch, tmp_path):
    _isolate_app_state(monkeypatch, tmp_path)
    monkeypatch.setattr(main_module, "RATE_LIMIT_SEARCH", 2)

    with TestClient(main_module.app) as client:
        r1 = client.post("/search", json={"question": "q1"})
        r2 = client.post("/search", json={"question": "q2"})
        r3 = client.post("/search", json={"question": "q3"})

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert "Retry-After" in r3.headers


def test_cors_header_allowed_origin(monkeypatch, tmp_path):
    _isolate_app_state(monkeypatch, tmp_path)
    with TestClient(main_module.app) as client:
        response = client.options(
            "/search",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )

    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_download_models_verify_and_skip_existing(tmp_path):
    model_dir = tmp_path / "embed"
    model_dir.mkdir()
    (model_dir / "model.onnx").write_bytes(b"onnx-data")
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    spec = (
        {
            "name": "test",
            "repo": "example/repo",
            "target_dir": model_dir,
            "files": (
                ("model.onnx", ("model.onnx",)),
                ("config.json", ("config.json",)),
                ("tokenizer.json", ("tokenizer.json",)),
            ),
        },
    )

    missing = download_models_module.verify_models(spec)
    assert len(missing) == 1
    assert missing[0][1].name == "tokenizer.json"

    calls = []

    def fake_downloader(url: str, destination: Path) -> int:
        calls.append(url)
        destination.write_bytes(b"{}")
        return 2

    counts = download_models_module.download_models(spec, downloader=fake_downloader)
    assert counts == {"downloaded": 1, "skipped": 2}
    assert len(calls) == 1
    assert download_models_module.verify_models(spec) == []
