import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import backend.main as main_module
from backend.config import DATA_DIR
from backend.retrieval_lab_service import METHOD_ORDER, RetrievalLabService, SCORE_TYPES
from backend.retrieval_service import RetrievalService
from backend.vector_store import VectorStore


def _make_chunk(doc_id, doc_name, page, index, text):
    return {
        "document_id": doc_id,
        "document_name": doc_name,
        "page_number": page,
        "chunk_index": index,
        "text": text,
    }


def _embed(texts):
    rows = []
    for text in texts:
        low = text.lower()
        vec = np.array(
            [
                float("dense" in low or "dpr" in low) + 0.1,
                float("bm25" in low or "sparse" in low) + 0.1,
                float("rag" in low) + 0.1,
                float("self" in low) + 0.1,
            ],
            dtype=np.float32,
        )
        vec /= np.linalg.norm(vec)
        rows.append(vec)
    return np.vstack(rows)


class FakeReranker:
    def __init__(self, *, error=None):
        self.error = error
        self.model_dir = Path("/fake/local/ms-marco-MiniLM-L6-v2")

    def rerank(self, query, candidates, top_k=None, batch_size=8):
        if self.error is not None:
            raise self.error
        scored = []
        for idx, candidate in enumerate(reversed(candidates)):
            item = dict(candidate)
            item["reranker_score"] = float(len(candidates) - idx)
            scored.append(item)
        return scored[:top_k] if top_k is not None else scored


@pytest.fixture
def isolated_lab(monkeypatch, tmp_path):
    store = VectorStore(dimension=4)
    chunks = [
        _make_chunk("doc-1", "dpr.pdf", 1, 0, "Dense passage retrieval DPR vectors."),
        _make_chunk("doc-2", "bm25.pdf", 1, 0, "BM25 sparse keyword matching."),
        _make_chunk("doc-3", "rag.pdf", 1, 0, "RAG combines parametric and non-parametric memory."),
    ]
    store.add_chunks(chunks, _embed([c["text"] for c in chunks]))

    reranker = FakeReranker()
    retrieval = RetrievalService(store, _embed, reranker=reranker)
    retrieval.refresh()

    lab = RetrievalLabService(
        live_retrieval_service_getter=lambda: retrieval,
        live_vector_store_getter=lambda: store,
        embedding_function=_embed,
        data_dir=tmp_path,
    )

    monkeypatch.setattr(main_module, "vector_store", store)
    monkeypatch.setattr(main_module, "retrieval_service", retrieval)
    monkeypatch.setattr(main_module, "retrieval_lab_service", lab)
    # Prevent TestClient lifespan from touching user DB or embeddings.
    monkeypatch.setattr(main_module, "initialize_database", lambda: None)
    monkeypatch.setattr(
        main_module.restoration_service,
        "restore",
        lambda: {"restored_documents": 0, "skipped_documents": 0},
    )

    return store, retrieval, lab, tmp_path


def test_status_endpoint_reports_readiness_without_path_leak(isolated_lab):
    _, _, _, _ = isolated_lab

    with TestClient(main_module.app) as client:
        response = client.get("/retrieval-lab/status")

    assert response.status_code == 200
    body = response.json()
    assert body["live"] == {"ready": True, "chunk_count": 3}
    assert body["benchmark"]["index_loaded"] is False
    assert body["reranker"]["available"] is True
    assert body["reranker"]["status"] == "available"
    assert body["reranker"]["model_dir_name"] == "ms-marco-MiniLM-L6-v2"
    assert "/fake/local" not in json.dumps(body)


def test_compare_live_endpoint_default_candidate_k_and_schema(isolated_lab):
    with TestClient(main_module.app) as client:
        response = client.post(
            "/retrieval-lab/compare",
            json={"query": "dense DPR", "top_k": 2},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["corpus"] == "live"
    assert body["top_k"] == 2
    assert body["candidate_k"] == 20
    assert list(body["methods"].keys()) == list(METHOD_ORDER)
    assert body["reranker"]["status"] == "available"
    for method in METHOD_ORDER:
        assert body["methods"][method]["score_type"] == SCORE_TYPES[method]
        assert body["methods"][method]["status"] == "ok"


def test_compare_benchmark_endpoint_isolated(isolated_lab):
    store, _, _, tmp_path = isolated_lab
    original_chunks = list(store.chunks)

    bench_chunk = _make_chunk("bench-1", "bench.pdf", 1, 0, "Dense benchmark passage.")
    (tmp_path / "benchmark_chunks.jsonl").write_text(
        json.dumps(bench_chunk) + "\n",
        encoding="utf-8",
    )

    with TestClient(main_module.app) as client:
        response = client.post(
            "/retrieval-lab/compare",
            json={"query": "dense benchmark", "corpus": "benchmark", "top_k": 1},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["corpus"] == "benchmark"
    assert body["corpus_chunk_count"] == 1
    assert body["methods"]["reranked"]["status"] == "ok"
    assert store.chunks == original_chunks


def test_compare_reranker_unavailable_returns_200_partial(isolated_lab):
    _, retrieval, _, _ = isolated_lab
    retrieval.reranker = None

    with TestClient(main_module.app) as client:
        response = client.post("/retrieval-lab/compare", json={"query": "dense DPR"})

    assert response.status_code == 200
    body = response.json()
    assert body["reranker"]["available"] is False
    assert body["reranker"]["status"] == "unavailable"
    assert body["methods"]["reranked"]["status"] == "unavailable"
    assert body["methods"]["reranked"]["results"] == []
    assert body["methods"]["hybrid_rrf"]["status"] == "ok"
    assert len(body["methods"]["hybrid_rrf"]["results"]) > 0


def test_compare_reranker_error_returns_200_partial(isolated_lab):
    _, retrieval, _, _ = isolated_lab
    retrieval.reranker = FakeReranker(error=RuntimeError(r"inference boom at C:\secret\model.onnx"))

    with TestClient(main_module.app) as client:
        response = client.post("/retrieval-lab/compare", json={"query": "dense DPR"})

    assert response.status_code == 200
    body = response.json()
    assert body["reranker"]["available"] is True
    assert body["reranker"]["status"] == "error"
    assert body["reranker"]["error"] == "Cross-encoder reranker execution failed."
    assert body["methods"]["reranked"]["status"] == "error"
    assert body["methods"]["reranked"]["results"] == []
    assert body["methods"]["reranked"]["error"] == "Cross-encoder reranker execution failed."
    assert "inference boom" not in json.dumps(body)
    assert r"C:\secret" not in json.dumps(body)
    assert body["methods"]["hybrid_rrf"]["status"] == "ok"


@pytest.mark.parametrize(
    ("payload", "expected_status"),
    [
        ({"query": "   "}, 400),
        ({"query": "dense", "corpus": "unknown"}, 422),
        ({"query": "dense", "top_k": True}, 422),
        ({"query": "dense", "candidate_k": False}, 422),
        ({"query": "dense", "reranker_batch_size": True}, 422),
        ({"query": "dense", "top_k": 10, "candidate_k": 5}, 422),
        ({"query": "dense", "top_k": 0}, 422),
        ({"query": "dense", "top_k": 21}, 422),
        ({"query": "dense", "candidate_k": 101}, 422),
    ],
)
def test_compare_validation_errors(isolated_lab, payload, expected_status):
    with TestClient(main_module.app) as client:
        response = client.post("/retrieval-lab/compare", json=payload)

    assert response.status_code == expected_status


def test_compare_empty_live_store_returns_400(isolated_lab):
    store, retrieval, _, _ = isolated_lab
    store.chunks = []
    retrieval.refresh()

    with TestClient(main_module.app) as client:
        response = client.post("/retrieval-lab/compare", json={"query": "dense"})

    assert response.status_code == 400
    assert response.json()["detail"] == "Upload a PDF before searching."


def test_compare_missing_benchmark_corpus_returns_503(isolated_lab):
    with TestClient(main_module.app) as client:
        response = client.post(
            "/retrieval-lab/compare",
            json={"query": "dense", "corpus": "benchmark"},
        )

    assert response.status_code == 503


def test_corrupt_benchmark_files_return_sanitized_503(isolated_lab):
    _, _, _, tmp_path = isolated_lab
    (tmp_path / "benchmark_chunks.jsonl").write_text("{corrupt\n", encoding="utf-8")
    (tmp_path / "benchmark_questions.json").write_text("{corrupt\n", encoding="utf-8")

    with TestClient(main_module.app) as client:
        compare_resp = client.post(
            "/retrieval-lab/compare",
            json={"query": "dense", "corpus": "benchmark"},
        )
        summary_resp = client.get("/retrieval-lab/benchmarks")
        detail_resp = client.get("/retrieval-lab/benchmarks/dpr-q01")

    assert compare_resp.status_code == 503
    assert compare_resp.json()["detail"] == "Benchmark chunk dataset contains invalid JSON."
    assert str(tmp_path) not in compare_resp.text

    assert summary_resp.status_code == 503
    assert summary_resp.json()["detail"] == "Benchmark questions file could not be read or contains invalid JSON."
    assert str(tmp_path) not in summary_resp.text

    assert detail_resp.status_code == 503
    assert detail_resp.json()["detail"] == "Benchmark questions file could not be read or contains invalid JSON."
    assert str(tmp_path) not in detail_resp.text


def test_benchmark_endpoints_with_real_reports(monkeypatch):
    real_lab = RetrievalLabService(data_dir=DATA_DIR)
    monkeypatch.setattr(main_module, "retrieval_lab_service", real_lab)
    monkeypatch.setattr(main_module, "initialize_database", lambda: None)
    monkeypatch.setattr(
        main_module.restoration_service,
        "restore",
        lambda: {"restored_documents": 0, "skipped_documents": 0},
    )

    with TestClient(main_module.app) as client:
        summary_resp = client.get("/retrieval-lab/benchmarks")
        detail_resp = client.get("/retrieval-lab/benchmarks/dpr-q01")
        missing_resp = client.get("/retrieval-lab/benchmarks/no-such-q")

    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert summary["available_methods"] == list(METHOD_ORDER)
    assert summary["question_count"] == 12
    assert "model_directory" not in json.dumps(summary)

    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["question_id"] == "dpr-q01"
    assert detail["methods"]["hybrid_rrf"]["results"][0]["chunk"]["text"].strip()
    assert detail["methods"]["reranked"]["score_type"] == "cross_encoder_logit"

    assert missing_resp.status_code == 404


def test_existing_search_endpoint_unchanged(isolated_lab):
    with TestClient(main_module.app) as client:
        response = client.post("/search", json={"question": "dense DPR", "top_k": 2})

    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"question", "retrieval_method", "results"}
    assert body["retrieval_method"] == "hybrid"
    assert len(body["results"]) == 2
