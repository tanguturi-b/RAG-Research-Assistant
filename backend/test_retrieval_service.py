
import numpy as np
import pytest

from backend.retrieval_service import RetrievalService


class FakeVectorStore:

    def __init__(self):
        self.chunks = []
        self.last_top_k = None

    def add_chunks(self, chunks):
        self.chunks.extend(chunks)

    def search(self, query_embedding, top_k=5):
        self.last_top_k = top_k

        results = []

        for chunk in self.chunks:
            text = chunk["text"].lower()

            if "automata" in text or "dfa" in text:
                results.append({
                    "score": 0.9,
                    "chunk": chunk
                })

        return results[:top_k]


def fake_embedding_function(texts):
    return np.array([[0.1, 0.2, 0.3] for _ in texts])


def make_chunk(document_id, index, text):
    return {
        "document_id": document_id,
        "document_name": f"{document_id}.pdf",
        "page_number": 1,
        "chunk_index": index,
        "text": text
    }


@pytest.fixture
def retrieval_setup():
    vector_store = FakeVectorStore()

    vector_store.add_chunks([
        make_chunk("doc-1", 0, "DFA is a deterministic automata model."),
        make_chunk("doc-1", 1, "NFA supports nondeterministic transitions.")
    ])

    service = RetrievalService(
        vector_store,
        fake_embedding_function
    )

    service.refresh()

    return vector_store, service


def test_hybrid_search_returns_results(retrieval_setup):
    _, service = retrieval_setup

    results = service.search("DFA automata")

    assert len(results) > 0



def test_bm25_uses_all_indexed_documents(retrieval_setup):
    vector_store, service = retrieval_setup

    vector_store.add_chunks([
        make_chunk(
            "doc-2",
            0,
            "Epsilon transitions are used in NFA."
        )
    ])

    service.refresh()

    # Test BM25 independently to verify the new document
    # was included in its refreshed index.
    results = service.keyword_retriever.search(
        "epsilon transitions",
        top_k=5
    )

    assert len(results) > 0
    assert results[0]["chunk"]["document_id"] == "doc-2"



def test_semantic_retriever_receives_candidate_k(retrieval_setup):
    vector_store, service = retrieval_setup

    service.search("DFA automata", top_k=2, candidate_k=7)

    assert vector_store.last_top_k == 7


def test_default_candidate_k(retrieval_setup):
    vector_store, service = retrieval_setup

    service.search("DFA automata", top_k=5)

    assert vector_store.last_top_k == 20


def test_empty_query_is_rejected(retrieval_setup):
    _, service = retrieval_setup

    with pytest.raises(ValueError):
        service.search("   ")


def test_invalid_top_k_is_rejected(retrieval_setup):
    _, service = retrieval_setup

    with pytest.raises(ValueError):
        service.search("DFA", top_k=0)


def test_invalid_candidate_k_is_rejected(retrieval_setup):
    _, service = retrieval_setup

    with pytest.raises(ValueError):
        service.search("DFA", candidate_k=0)


def test_empty_index_returns_no_results():
    vector_store = FakeVectorStore()

    service = RetrievalService(
        vector_store,
        fake_embedding_function
    )

    service.refresh()

    results = service.search("automata")

    assert results == []


class FakeReranker:

    def __init__(self, ranked_indices=None, error=None):
        self.ranked_indices = ranked_indices
        self.error = error
        self.calls = []

    def rerank(self, query, candidates, top_k=None, batch_size=8):
        self.calls.append({
            "query": query,
            "candidates": candidates,
            "top_k": top_k,
            "batch_size": batch_size,
        })
        if self.error is not None:
            raise self.error

        candidates = list(candidates)
        if self.ranked_indices is not None:
            candidates = [candidates[index] for index in self.ranked_indices]
        for index, candidate in enumerate(candidates):
            candidate = dict(candidate)
            candidate["reranker_score"] = float(len(candidates) - index)
        # Rebuild to preserve metadata and attach scores.
        reranked = []
        for index, candidate in enumerate(candidates):
            copied = {
                key: value
                for key, value in candidate.items()
                if key != "reranker_score"
            }
            copied["reranker_score"] = float(len(candidates) - index)
            reranked.append(copied)
        return reranked[:top_k]


def test_reranked_search_reorders_and_preserves_metadata(retrieval_setup):
    vector_store, service = retrieval_setup
    reranker = FakeReranker(ranked_indices=[1, 0])
    service.reranker = reranker
    candidates = [
        {
            "score": 0.9,
            "chunk": make_chunk("doc", 0, "Original first"),
            "retriever_ranks": {"semantic": 1},
        },
        {
            "score": 0.8,
            "chunk": make_chunk("doc", 1, "Reranker preferred"),
            "retriever_ranks": {"keyword": 1},
        },
    ]
    service.hybrid_retriever.get_fused_candidates = (
        lambda query, candidate_k: candidates
    )

    results = service.reranked_search(
        "DFA automata",
        top_k=2,
        candidate_k=7,
        reranker_batch_size=3,
    )

    assert len(results) == 2
    assert results[0]["chunk"]["chunk_index"] == 1
    assert reranker.calls[0]["top_k"] == 2
    assert reranker.calls[0]["batch_size"] == 3
    assert "retriever_ranks" in results[0]
    assert "reranker_score" in results[0]


def test_reranked_search_uses_full_fused_pool(retrieval_setup):
    _, service = retrieval_setup
    reranker = FakeReranker()
    service.reranker = reranker

    service.reranked_search("DFA", top_k=1, candidate_k=20)

    candidates = reranker.calls[0]["candidates"]
    assert len(candidates) >= 1
    assert all("chunk" in candidate for candidate in candidates)


def test_reranked_search_empty_pool():
    vector_store = FakeVectorStore()
    reranker = FakeReranker()
    service = RetrievalService(
        vector_store,
        fake_embedding_function,
        reranker=reranker,
    )
    service.refresh()

    assert service.reranked_search("automata") == []
    assert reranker.calls == []


def test_reranked_search_requires_reranker(retrieval_setup):
    _, service = retrieval_setup

    with pytest.raises(ValueError, match="reranker"):
        service.reranked_search("DFA")


def test_search_is_unchanged_when_reranker_is_configured(retrieval_setup):
    _, service = retrieval_setup
    service.reranker = FakeReranker()

    ordinary = service.search("DFA")

    assert len(ordinary) > 0
    assert all("reranker_score" not in result for result in ordinary)


def test_reranked_search_rejects_non_callable_reranker(retrieval_setup):
    _, service = retrieval_setup
    service.reranker = object()

    with pytest.raises(ValueError, match="callable rerank"):
        service.reranked_search("DFA")

    class NonCallableReranker:
        rerank = None

    service.reranker = NonCallableReranker()
    with pytest.raises(ValueError, match="callable rerank"):
        service.reranked_search("DFA")


def test_reranked_search_rejects_non_string_query(retrieval_setup):
    _, service = retrieval_setup
    service.reranker = FakeReranker()

    with pytest.raises(TypeError, match="string"):
        service.reranked_search(123)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"top_k": 0}, ValueError),
        ({"candidate_k": 0}, ValueError),
        ({"reranker_batch_size": 0}, ValueError),
        ({"top_k": True}, TypeError),
        ({"candidate_k": True}, TypeError),
        ({"reranker_batch_size": True}, TypeError),
    ],
)
def test_reranked_search_invalid_arguments(retrieval_setup, kwargs, error):
    _, service = retrieval_setup
    service.reranker = FakeReranker()

    with pytest.raises(error):
        service.reranked_search("DFA", **kwargs)


def test_reranked_search_does_not_fallback_on_reranker_error(retrieval_setup):
    _, service = retrieval_setup
    service.reranker = FakeReranker(error=RuntimeError("reranker failed"))

    with pytest.raises(RuntimeError, match="Reranker failed"):
        service.reranked_search("DFA")


def test_reranked_search_wraps_unexpected_reranker_exception(retrieval_setup):
    _, service = retrieval_setup

    class UnexpectedFailureReranker:
        def rerank(self, query, candidates, top_k=None, batch_size=8):
            raise LookupError("unexpected reranker failure")

    service.reranker = UnexpectedFailureReranker()

    with pytest.raises(RuntimeError, match="Reranker failed: unexpected reranker failure"):
        service.reranked_search("DFA")


@pytest.mark.parametrize(
    "output",
    [
        None,
        {},
        [None],
        [{}],
        [{"chunk": {}, "reranker_score": 1.0}],
        [{"chunk": make_chunk("doc", 0, "text"), "reranker_score": True}],
        [{"chunk": make_chunk("doc", 0, "text"), "reranker_score": float("nan")}],
        [{"chunk": make_chunk("doc", 0, "text"), "reranker_score": float("inf")}],
    ],
)
def test_reranked_search_rejects_malformed_output(
    retrieval_setup,
    output,
):
    _, service = retrieval_setup

    class MalformedReranker:
        def rerank(self, query, candidates, top_k=None, batch_size=8):
            return output

    service.reranker = MalformedReranker()

    with pytest.raises(RuntimeError, match="Reranker failed"):
        service.reranked_search("DFA")


def test_reranked_search_can_recover_candidate_outside_original_top_five(
    retrieval_setup,
):
    _, service = retrieval_setup
    reranker = FakeReranker(ranked_indices=list(reversed(range(6))))
    service.reranker = reranker
    candidates = [
        {
            "score": 1.0,
            "chunk": make_chunk("doc", index, f"Chunk {index}"),
            "retriever_ranks": {"semantic": index + 1},
        }
        for index in range(6)
    ]
    service.hybrid_retriever.get_fused_candidates = (
        lambda query, candidate_k: candidates
    )

    results = service.reranked_search("query", top_k=1, candidate_k=20)

    assert results[0]["chunk"]["chunk_index"] == 5


def test_reranked_search_exact_output_count(retrieval_setup):
    _, service = retrieval_setup
    reranker = FakeReranker()
    service.reranker = reranker

    results = service.reranked_search("DFA", top_k=10, candidate_k=20)

    assert len(results) <= 10
    assert len(results) == min(10, len(reranker.calls[0]["candidates"]))


def test_reranked_search_deduplicates_fused_candidates(retrieval_setup):
    _, service = retrieval_setup
    reranker = FakeReranker()
    service.reranker = reranker
    chunk = make_chunk("doc", 0, "Duplicate")
    candidates = [
        {
            "score": 0.2,
            "chunk": chunk,
            "retriever_ranks": {"semantic": 1},
        },
        {
            "score": 0.1,
            "chunk": dict(chunk),
            "retriever_ranks": {"keyword": 1},
        },
    ]
    service.hybrid_retriever.get_fused_candidates = (
        lambda query, candidate_k: candidates
    )

    service.reranked_search("query", top_k=5, candidate_k=20)

    assert len(reranker.calls[0]["candidates"]) == 1
