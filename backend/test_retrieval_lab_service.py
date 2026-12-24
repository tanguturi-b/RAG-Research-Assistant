import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from backend.config import DATA_DIR
from backend.retrieval_lab_service import (
    BenchmarkQuestionNotFoundError,
    BenchmarkUnavailableError,
    CorpusEmptyError,
    METHOD_ORDER,
    RetrievalLabService,
    SCORE_TYPES,
    deduplicate_results,
    detect_duplicate_corpus_identities,
    fuse_candidates,
    normalize_chunk,
)
from backend.retrieval_service import RetrievalService
from backend.vector_store import VectorStore


def _make_chunk(
    doc_id: str,
    doc_name: str,
    page: int,
    index: int,
    text: str,
    **extra,
):
    chunk = {
        "document_id": doc_id,
        "document_name": doc_name,
        "page_number": page,
        "chunk_index": index,
        "text": text,
    }
    chunk.update(extra)
    return chunk


def _deterministic_embedder(texts):
    vectors = []
    for text in texts:
        lowered = text.lower()
        vec = np.array(
            [
                float(lowered.count("dense") + lowered.count("dpr") + 0.1),
                float(lowered.count("bm25") + lowered.count("sparse") + 0.1),
                float(lowered.count("rag") + lowered.count("retrieval") + 0.1),
                float(lowered.count("self") + lowered.count("reflection") + 0.1),
            ],
            dtype=np.float32,
        )
        vec /= np.linalg.norm(vec)
        vectors.append(vec)
    return np.vstack(vectors)


class CountingEmbedder:
    def __init__(self, base_fn=_deterministic_embedder, sleep_s: float = 0.0):
        self.base_fn = base_fn
        self.sleep_s = sleep_s
        self.calls = []
        self._active = 0
        self.max_concurrent = 0
        self._counter_lock = threading.Lock()

    def __call__(self, texts):
        with self._counter_lock:
            self.calls.append(list(texts))
            self._active += 1
            if self._active > self.max_concurrent:
                self.max_concurrent = self._active
        try:
            if self.sleep_s > 0:
                time.sleep(self.sleep_s)
            return self.base_fn(texts)
        finally:
            with self._counter_lock:
                self._active -= 1


class FakeReranker:
    def __init__(
        self,
        *,
        promote_last: bool = False,
        error: Exception | None = None,
        custom_output=None,
        sleep_s: float = 0.0,
        model_dir: str | Path | None = "/some/local/path/ms-marco-MiniLM-L6-v2",
    ):
        self.promote_last = promote_last
        self.error = error
        self.custom_output = custom_output
        self.sleep_s = sleep_s
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.calls = []
        self._active = 0
        self.max_concurrent = 0
        self._counter_lock = threading.Lock()

    def rerank(self, query, candidates, top_k=None, batch_size=8):
        with self._counter_lock:
            self.calls.append({
                "query": query,
                "candidates": list(candidates),
                "top_k": top_k,
                "batch_size": batch_size,
            })
            self._active += 1
            if self._active > self.max_concurrent:
                self.max_concurrent = self._active
        try:
            if self.sleep_s > 0:
                time.sleep(self.sleep_s)
            if self.error is not None:
                raise self.error
            if self.custom_output is not None:
                return self.custom_output

            ordered = list(candidates)
            if self.promote_last and len(ordered) > 1:
                ordered = [ordered[-1]] + ordered[:-1]

            scored = []
            for idx, candidate in enumerate(ordered):
                copied = {
                    "score": candidate["score"],
                    "chunk": dict(candidate["chunk"]),
                    "retriever_ranks": dict(candidate.get("retriever_ranks", {})),
                    "reranker_score": float(len(ordered) - idx),
                }
                scored.append(copied)
            return scored[:top_k] if top_k is not None else scored
        finally:
            with self._counter_lock:
                self._active -= 1


def _build_live_setup(chunks, embedder=None, reranker=None):
    embed_fn = embedder or CountingEmbedder()
    store = VectorStore(dimension=4)
    if chunks:
        store.add_chunks(chunks, _deterministic_embedder([c["text"] for c in chunks]))
    retrieval = RetrievalService(store, embed_fn, reranker=reranker)
    retrieval.refresh()
    return store, retrieval, embed_fn


@pytest.fixture
def sample_live_chunks():
    return [
        _make_chunk("doc-1", "dpr.pdf", 1, 0, "Dense passage retrieval DPR uses dense vectors."),
        _make_chunk("doc-1", "dpr.pdf", 2, 1, "BM25 is a sparse lexical term matching method."),
        _make_chunk("doc-2", "rag.pdf", 1, 0, "RAG combines parametric and non-parametric retrieval."),
        _make_chunk("doc-3", "selfrag.pdf", 1, 0, "Self RAG uses reflection tokens for adaptive retrieval."),
        _make_chunk("doc-4", "other.pdf", 1, 0, "Completely unrelated cooking recipe about pasta."),
        _make_chunk("doc-5", "notes.pdf", 1, 0, "Extra dense semantic retrieval paragraph for pool."),
    ]


def test_compare_runs_all_four_methods_with_single_embedding_and_labels(sample_live_chunks):
    reranker = FakeReranker()
    embedder = CountingEmbedder()
    _, live_retrieval, _ = _build_live_setup(sample_live_chunks, embedder=embedder, reranker=reranker)
    lab = RetrievalLabService(
        live_retrieval_service=live_retrieval,
        embedding_function=embedder,
    )

    result = lab.compare("dense retrieval", corpus="live", top_k=3)

    assert result["corpus"] == "live"
    assert result["top_k"] == 3
    assert result["candidate_k"] == 20
    assert result["rrf_k"] == 60
    assert result["corpus_chunk_count"] == len(sample_live_chunks)
    assert list(result["methods"].keys()) == list(METHOD_ORDER)
    assert "reranked" in result["methods"]
    assert "hybrid_reranked" not in result["methods"]

    # Query embedding computed exactly once per compare call.
    assert len(embedder.calls) == 1
    assert embedder.calls[0] == ["dense retrieval"]

    # Score type labels and cosine explanation.
    for method in METHOD_ORDER:
        payload = result["methods"][method]
        assert payload["status"] == "ok"
        assert payload["available"] is True
        assert payload["score_type"] == SCORE_TYPES[method]
        assert payload["latency_ms"] >= 0.0
        assert payload["total_latency_ms"] >= 0.0
        for item in payload["results"]:
            assert item["score_type"] == SCORE_TYPES[method]
            assert "secondary_scores" in item
            assert "identity_key" in item
            assert "display_identity" in item

    assert "cosine similarity" in result["methods"]["semantic"]["score_description"].lower()
    assert result["timings_ms"]["query_embedding_ms"] >= 0.0
    assert result["timings_ms"]["bm25_search_ms"] >= 0.0
    assert result["timings_ms"]["semantic_search_ms"] >= 0.0
    assert result["timings_ms"]["rrf_fusion_ms"] >= 0.0
    assert result["timings_ms"]["rerank_ms"] >= 0.0
    assert result["timings_ms"]["total_ms"] >= 0.0
    assert result["reranker"]["status"] == "available"
    assert result["reranker"]["available"] is True


def test_reranked_receives_full_consistent_candidate_pool_and_can_promote(sample_live_chunks):
    reranker = FakeReranker(promote_last=True)
    _, live_retrieval, embedder = _build_live_setup(sample_live_chunks, reranker=reranker)
    lab = RetrievalLabService(
        live_retrieval_service=live_retrieval,
        embedding_function=embedder,
    )

    result = lab.compare("dense retrieval", corpus="live", top_k=2, candidate_k=20)

    pool = result["candidate_pool"]
    assert pool["unique_fused_candidates"] >= 4
    assert pool["cross_encoder_input_count"] == pool["unique_fused_candidates"]
    assert len(reranker.calls) == 1
    assert len(reranker.calls[0]["candidates"]) == pool["unique_fused_candidates"]
    assert reranker.calls[0]["top_k"] == 2

    hybrid_top_ids = {item["identity_key"] for item in result["methods"]["hybrid_rrf"]["results"]}
    reranked_top_id = result["methods"]["reranked"]["results"][0]["identity_key"]
    assert reranked_top_id not in hybrid_top_ids
    # Secondary scores preserve original RRF score alongside cross-encoder logit.
    reranked_first = result["methods"]["reranked"]["results"][0]
    assert reranked_first["secondary_scores"]["rrf_score"] is not None
    assert reranked_first["secondary_scores"]["reranker_score"] == reranked_first["score"]


@pytest.mark.parametrize("bad_reranker", [None, object()])
def test_reranker_unavailable_does_not_substitute_hybrid(sample_live_chunks, bad_reranker):
    _, live_retrieval, embedder = _build_live_setup(sample_live_chunks, reranker=bad_reranker)
    lab = RetrievalLabService(
        live_retrieval_service=live_retrieval,
        embedding_function=embedder,
    )

    result = lab.compare("dense retrieval", corpus="live", top_k=3)

    assert result["reranker"]["available"] is False
    assert result["reranker"]["status"] == "unavailable"
    assert result["reranker"]["error"]

    reranked = result["methods"]["reranked"]
    assert reranked["status"] == "unavailable"
    assert reranked["available"] is False
    assert reranked["results"] == []
    assert reranked["returned_count"] == 0
    assert reranked["latency_ms"] is None
    assert result["timings_ms"]["rerank_ms"] is None

    # Other three methods still succeed with partial results.
    assert result["methods"]["bm25"]["status"] == "ok"
    assert result["methods"]["semantic"]["status"] == "ok"
    assert result["methods"]["hybrid_rrf"]["status"] == "ok"
    assert len(result["methods"]["hybrid_rrf"]["results"]) == 3


def test_reranker_execution_error_distinct_from_unavailable(sample_live_chunks, caplog):
    secret_path = r"C:\secret\internal\model.onnx"
    reranker = FakeReranker(error=RuntimeError(f"ONNX session exploded at {secret_path}"))
    _, live_retrieval, embedder = _build_live_setup(sample_live_chunks, reranker=reranker)
    lab = RetrievalLabService(
        live_retrieval_service=live_retrieval,
        embedding_function=embedder,
    )

    with caplog.at_level("ERROR", logger="backend.retrieval_lab_service"):
        result = lab.compare("dense retrieval", corpus="live", top_k=3)

    assert result["reranker"]["available"] is True
    assert result["reranker"]["status"] == "error"
    assert result["reranker"]["error"] == "Cross-encoder reranker execution failed."
    assert secret_path not in json.dumps(result)
    assert "ONNX session exploded" not in json.dumps(result)
    assert any("ONNX session exploded" in record.getMessage() or (record.exc_info and "ONNX session exploded" in str(record.exc_info[1])) for record in caplog.records)

    reranked = result["methods"]["reranked"]
    assert reranked["status"] == "error"
    assert reranked["available"] is True
    assert reranked["error"] == "Cross-encoder reranker execution failed."
    assert reranked["results"] == []
    assert reranked["returned_count"] == 0
    assert reranked["latency_ms"] is None
    assert result["timings_ms"]["rerank_ms"] is None

    # Hybrid results are intact and never copied into reranked.
    assert result["methods"]["bm25"]["status"] == "ok"
    assert result["methods"]["semantic"]["status"] == "ok"
    assert result["methods"]["hybrid_rrf"]["status"] == "ok"
    assert len(result["methods"]["hybrid_rrf"]["results"]) == 3


@pytest.mark.parametrize(
    "malformed_output",
    [
        "not-a-list",
        [{"chunk": {"text": "unknown chunk"}, "reranker_score": 1.0}],
        [{"chunk": {"text": ""}, "reranker_score": 1.0}],
        [{"chunk": _make_chunk("doc-1", "dpr.pdf", 1, 0, "Dense passage retrieval DPR uses dense vectors."), "reranker_score": True}],
        [{"chunk": _make_chunk("doc-1", "dpr.pdf", 1, 0, "Dense passage retrieval DPR uses dense vectors."), "reranker_score": float("nan")}],
        [{"chunk": _make_chunk("doc-1", "dpr.pdf", 1, 0, "Dense passage retrieval DPR uses dense vectors."), "reranker_score": float("inf")}],
        [],
    ],
)
def test_reranker_malformed_output_returns_error_status(sample_live_chunks, malformed_output):
    reranker = FakeReranker(custom_output=malformed_output)
    _, live_retrieval, embedder = _build_live_setup(sample_live_chunks, reranker=reranker)
    lab = RetrievalLabService(
        live_retrieval_service=live_retrieval,
        embedding_function=embedder,
    )

    result = lab.compare("dense retrieval", corpus="live", top_k=2)

    assert result["reranker"]["available"] is True
    assert result["reranker"]["status"] == "error"
    assert result["methods"]["reranked"]["status"] == "error"
    assert result["methods"]["reranked"]["results"] == []


def test_handles_fewer_than_top_k_bm25_results_including_zero(sample_live_chunks):
    reranker = FakeReranker()
    _, live_retrieval, embedder = _build_live_setup(sample_live_chunks, reranker=reranker)
    lab = RetrievalLabService(
        live_retrieval_service=live_retrieval,
        embedding_function=embedder,
    )

    result = lab.compare("zzznonexistenttokenxyz", corpus="live", top_k=4)

    bm25 = result["methods"]["bm25"]
    assert bm25["status"] == "ok"
    assert bm25["returned_count"] == 0
    assert bm25["results"] == []
    assert result["diagnostics"]["bm25_shortfall"] == 4
    assert any("BM25 returned 0 of 4" in w for w in result["diagnostics"]["warnings"])
    # Semantic, hybrid, and reranked still succeed.
    assert result["methods"]["semantic"]["returned_count"] == 4
    assert result["methods"]["hybrid_rrf"]["returned_count"] == 4
    assert result["methods"]["reranked"]["returned_count"] == 4


def test_handles_duplicate_chunk_identities_and_cross_document_collisions():
    c1 = _make_chunk("doc-a", "same.pdf", 1, 0, "Dense retrieval text.")
    c1_dup_upload = _make_chunk("doc-b", "same.pdf", 1, 0, "Dense retrieval text.")
    c2 = _make_chunk("doc-c", "other.pdf", 1, 0, "BM25 sparse retrieval.")

    # Direct helper checks.
    deduped, removed = deduplicate_results([
        {"score": 0.9, "chunk": c1},
        {"score": 0.8, "chunk": dict(c1)},
        {"score": 0.7, "chunk": c1_dup_upload},
    ])
    assert len(deduped) == 2
    assert removed == 1

    fused, raw_count, fused_removed = fuse_candidates(
        [{"score": 0.9, "chunk": c1}, {"score": 0.5, "chunk": dict(c1)}],
        [{"score": 5.0, "chunk": c1}, {"score": 2.0, "chunk": c2}],
        rrf_k=60,
    )
    assert raw_count == 4
    assert len(fused) == 2
    assert fused_removed == 2

    dup_count, has_dups = detect_duplicate_corpus_identities([c1, c1_dup_upload, c2])
    assert dup_count == 1
    assert has_dups is True

    # End-to-end compare detects duplicate display identities across document_id values.
    _, live_retrieval, embedder = _build_live_setup([c1, c1_dup_upload, c2], reranker=FakeReranker())
    lab = RetrievalLabService(live_retrieval_service=live_retrieval, embedding_function=embedder)
    result = lab.compare("dense retrieval", corpus="live", top_k=2)
    assert result["diagnostics"]["corpus_has_duplicate_display_identities"] is True
    assert result["diagnostics"]["duplicate_identities_in_corpus"] == 1
    assert any("duplicate" in w.lower() for w in result["diagnostics"]["warnings"])


def test_missing_optional_metadata_normalized_safely():
    minimal = {"text": "Only text is present."}
    normalized = normalize_chunk(minimal)
    assert normalized == {
        "chunk_id": None,
        "document_id": None,
        "document_name": None,
        "document_filename": None,
        "page_number": None,
        "chunk_index": None,
        "section_title": None,
        "section_type": None,
        "unit": None,
        "text": "Only text is present.",
    }

    _, live_retrieval, embedder = _build_live_setup([minimal], reranker=FakeReranker())
    lab = RetrievalLabService(live_retrieval_service=live_retrieval, embedding_function=embedder)
    result = lab.compare("text", corpus="live", top_k=1)
    item_chunk = result["methods"]["bm25"]["results"][0]["chunk"]
    assert item_chunk["text"] == "Only text is present."
    assert item_chunk["section_title"] is None
    assert item_chunk["chunk_id"] is None


def test_benchmark_corpus_lazy_cached_and_isolated_from_live(tmp_path):
    live_chunks = [_make_chunk("live-1", "live.pdf", 1, 0, "Live unique syllabus text.")]
    live_store, live_retrieval, _ = _build_live_setup(live_chunks, reranker=FakeReranker())
    original_live_chunks = list(live_store.chunks)

    bench_chunks = [
        _make_chunk("b-1", "bench_a.pdf", 1, 0, "Dense passage retrieval DPR paper."),
        _make_chunk("b-2", "bench_b.pdf", 1, 0, "RAG non-parametric memory paper."),
    ]
    bench_file = tmp_path / "benchmark_chunks.jsonl"
    bench_file.write_text(
        "\n".join(json.dumps(c) for c in bench_chunks) + "\n",
        encoding="utf-8",
    )

    embedder = CountingEmbedder()
    lab = RetrievalLabService(
        live_retrieval_service=live_retrieval,
        embedding_function=embedder,
        data_dir=tmp_path,
    )

    # Status must NOT trigger lazy benchmark index loading.
    status_before = lab.get_status()
    assert status_before["benchmark"]["available"] is True
    assert status_before["benchmark"]["chunk_count"] == 2
    assert status_before["benchmark"]["index_loaded"] is False
    assert embedder.calls == []

    # First benchmark compare builds and caches the isolated index.
    first = lab.compare("dense DPR", corpus="benchmark", top_k=2)
    assert first["corpus"] == "benchmark"
    assert first["corpus_chunk_count"] == 2
    assert len(embedder.calls) == 2  # 1 batch for corpus + 1 query embedding

    status_after = lab.get_status()
    assert status_after["benchmark"]["index_loaded"] is True

    # Second benchmark compare reuses the cached index (only 1 new query embedding call).
    second = lab.compare("RAG memory", corpus="benchmark", top_k=2)
    assert second["corpus_chunk_count"] == 2
    assert len(embedder.calls) == 3

    # Live VectorStore was completely untouched.
    assert live_store.chunks == original_live_chunks


def test_concurrent_live_and_benchmark_inference_is_serialized(tmp_path):
    live_chunks = [_make_chunk("l-1", "live.pdf", 1, 0, "Dense passage retrieval live.")]
    _, live_retrieval, _ = _build_live_setup(
        live_chunks,
        reranker=FakeReranker(sleep_s=0.02),
    )

    bench_chunks = [_make_chunk("b-1", "bench.pdf", 1, 0, "Dense passage retrieval bench.")]
    (tmp_path / "benchmark_chunks.jsonl").write_text(
        json.dumps(bench_chunks[0]) + "\n",
        encoding="utf-8",
    )

    embedder = CountingEmbedder(sleep_s=0.02)
    reranker = FakeReranker(sleep_s=0.02)
    live_retrieval.reranker = reranker
    lab = RetrievalLabService(
        live_retrieval_service=live_retrieval,
        embedding_function=embedder,
        data_dir=tmp_path,
    )

    def run(corpus):
        return lab.compare("dense retrieval", corpus=corpus, top_k=1)

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(run, "live"),
            executor.submit(run, "benchmark"),
            executor.submit(run, "live"),
            executor.submit(run, "benchmark"),
        ]
        results = [f.result() for f in futures]

    assert all(r["methods"]["reranked"]["status"] == "ok" for r in results)
    assert embedder.max_concurrent == 1
    assert reranker.max_concurrent == 1


def test_empty_live_corpus_raises(sample_live_chunks):
    _, live_retrieval, embedder = _build_live_setup([], reranker=FakeReranker())
    lab = RetrievalLabService(live_retrieval_service=live_retrieval, embedding_function=embedder)

    with pytest.raises(CorpusEmptyError):
        lab.compare("dense", corpus="live")


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"query": "   "}, ValueError),
        ({"query": "ok", "corpus": "invalid"}, ValueError),
        ({"query": "ok", "top_k": 0}, ValueError),
        ({"query": "ok", "top_k": True}, ValueError),
        ({"query": "ok", "candidate_k": 0}, ValueError),
        ({"query": "ok", "candidate_k": False}, ValueError),
        ({"query": "ok", "top_k": 10, "candidate_k": 5}, ValueError),
        ({"query": "ok", "reranker_batch_size": 0}, ValueError),
        ({"query": "ok", "reranker_batch_size": True}, ValueError),
    ],
)
def test_compare_rejects_invalid_arguments(sample_live_chunks, kwargs, exc_type):
    _, live_retrieval, embedder = _build_live_setup(sample_live_chunks, reranker=FakeReranker())
    lab = RetrievalLabService(live_retrieval_service=live_retrieval, embedding_function=embedder)

    with pytest.raises(exc_type):
        lab.compare(**kwargs)


def test_real_precomputed_benchmark_reports_read_only():
    lab = RetrievalLabService(data_dir=DATA_DIR)

    summary = lab.get_benchmark_summary()
    assert summary["available_methods"] == list(METHOD_ORDER)
    assert summary["missing_methods"] == []
    assert summary["question_count"] == 12
    assert summary["corpus_chunk_count"] == 322
    assert summary["cutoffs"] == [1, 3, 5]
    assert "model_directory" not in json.dumps(summary)
    for method in METHOD_ORDER:
        m = summary["methods"][method]
        assert m["status"] == "ok"
        assert m["score_type"] == SCORE_TYPES[method]
        assert set(m["macro_average"].keys()) == {"precision", "recall", "reciprocal_rank", "ndcg"}

    detail = lab.get_benchmark_question_comparison("dpr-q01")
    assert detail["question_id"] == "dpr-q01"
    assert len(detail["relevant_chunks"]) > 0
    assert list(detail["methods"].keys()) == list(METHOD_ORDER)
    # Hybrid report lacks inline chunk text; service must hydrate it from benchmark_chunks.jsonl.
    hybrid_first = detail["methods"]["hybrid_rrf"]["results"][0]
    assert hybrid_first["chunk"] is not None
    assert hybrid_first["chunk"]["text"].strip()
    assert isinstance(hybrid_first["is_relevant"], bool)
    # Reranked primary score is cross_encoder_logit and secondary preserves rrf_score.
    reranked_first = detail["methods"]["reranked"]["results"][0]
    assert reranked_first["score_type"] == "cross_encoder_logit"
    assert reranked_first["score"] == reranked_first["secondary_scores"]["reranker_score"]
    assert reranked_first["secondary_scores"]["rrf_score"] is not None

    with pytest.raises(BenchmarkQuestionNotFoundError):
        lab.get_benchmark_question_comparison("does-not-exist")


def test_benchmark_reports_handle_missing_and_corrupt_files(tmp_path):
    lab = RetrievalLabService(data_dir=tmp_path)
    with pytest.raises(BenchmarkUnavailableError):
        lab.get_benchmark_summary()

    # Add valid questions, corrupt bm25 report, omit others.
    (tmp_path / "benchmark_questions.json").write_text(
        json.dumps({"questions": [{"question_id": "q1", "question": "Test?"}]}),
        encoding="utf-8",
    )
    (tmp_path / "bm25_benchmark_results.json").write_text("{not valid json", encoding="utf-8")

    summary = lab.get_benchmark_summary()
    assert summary["methods"]["bm25"]["status"] == "invalid"
    assert summary["methods"]["bm25"]["error"] == "Precomputed report 'bm25_benchmark_results.json' is invalid or unreadable."
    assert summary["methods"]["semantic"]["status"] == "missing"
    assert summary["methods"]["hybrid_rrf"]["status"] == "missing"
    assert summary["methods"]["reranked"]["status"] == "missing"
    assert summary["available_methods"] == []


def test_benchmark_errors_sanitized_and_logged(tmp_path, caplog):
    from backend.retrieval_lab_service import load_benchmark_chunks

    bad_chunks = tmp_path / "benchmark_chunks.jsonl"
    bad_chunks.write_text("{broken json line\n", encoding="utf-8")
    with caplog.at_level("ERROR", logger="backend.retrieval_lab_service"):
        with pytest.raises(BenchmarkUnavailableError) as exc_info:
            load_benchmark_chunks(bad_chunks)
    assert str(exc_info.value) == "Benchmark chunk dataset contains invalid JSON."
    assert str(tmp_path) not in str(exc_info.value)
    assert any("Invalid JSON" in rec.getMessage() for rec in caplog.records)

    caplog.clear()
    (tmp_path / "benchmark_questions.json").write_text("{bad", encoding="utf-8")
    lab = RetrievalLabService(data_dir=tmp_path)
    with caplog.at_level("ERROR", logger="backend.retrieval_lab_service"):
        with pytest.raises(BenchmarkUnavailableError) as q_exc:
            lab.get_benchmark_summary()
    assert str(q_exc.value) == "Benchmark questions file could not be read or contains invalid JSON."
    assert str(tmp_path) not in str(q_exc.value)

    caplog.clear()
    (tmp_path / "benchmark_questions.json").write_text(
        json.dumps({"questions": [{"question_id": "q1", "question": "Test?"}]}),
        encoding="utf-8",
    )
    (tmp_path / "benchmark_relevance.json").write_text("{bad rel", encoding="utf-8")
    (tmp_path / "bm25_benchmark_results.json").write_text("{bad report", encoding="utf-8")
    with caplog.at_level("ERROR", logger="backend.retrieval_lab_service"):
        summary = lab.get_benchmark_summary()
    serialized = json.dumps(summary)
    assert str(tmp_path) not in serialized
    assert "Benchmark relevance labels could not be loaded." in summary["warnings"]
    assert "Expecting property name" not in serialized
    assert summary["methods"]["bm25"]["error"] == "Precomputed report 'bm25_benchmark_results.json' is invalid or unreadable."
