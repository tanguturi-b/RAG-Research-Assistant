
import pytest

from backend.hybrid_search import HybridSearch


class FakeRetriever:

    def __init__(self, results):
        self.results = results
        self.last_query = None
        self.last_top_k = None

    def search(self, query, top_k=5):
        self.last_query = query
        self.last_top_k = top_k
        return self.results[:top_k]


def make_result(name, rank_score=1.0):
    return {
        "score": rank_score,
        "chunk": {
            "document_id": "doc-001",
            "document_name": "paper.pdf",
            "page_number": 1,
            "chunk_index": name,
            "text": f"Chunk {name}"
        }
    }


def test_combines_both_retrievers():
    semantic = FakeRetriever([
        make_result(1),
        make_result(2)
    ])

    keyword = FakeRetriever([
        make_result(2),
        make_result(3)
    ])

    hybrid = HybridSearch(semantic, keyword)

    results = hybrid.search("automata", top_k=3)

    assert len(results) == 3
    assert results[0]["chunk"]["chunk_index"] == 2


def test_shared_chunk_gets_combined_score():
    semantic = FakeRetriever([make_result(1)])
    keyword = FakeRetriever([make_result(1)])

    hybrid = HybridSearch(semantic, keyword, rrf_k=60)

    results = hybrid.search("DFA", top_k=5)

    expected_score = (1 / 61) + (1 / 61)

    assert len(results) == 1
    assert results[0]["score"] == pytest.approx(expected_score)


def test_chunk_found_by_both_has_two_ranks():
    semantic = FakeRetriever([make_result(1)])
    keyword = FakeRetriever([make_result(1)])

    hybrid = HybridSearch(semantic, keyword)

    results = hybrid.search("DFA")

    assert results[0]["retriever_ranks"] == {
        "semantic": 1,
        "keyword": 1
    }


def test_empty_retrievers_return_empty():
    semantic = FakeRetriever([])
    keyword = FakeRetriever([])

    hybrid = HybridSearch(semantic, keyword)

    assert hybrid.search("unknown") == []


def test_top_k_limits_results():
    semantic = FakeRetriever([
        make_result(1),
        make_result(2),
        make_result(3)
    ])

    keyword = FakeRetriever([])

    hybrid = HybridSearch(semantic, keyword)

    results = hybrid.search("automata", top_k=2)

    assert len(results) == 2


def test_candidate_k_is_passed_to_retrievers():
    semantic = FakeRetriever([make_result(1)])
    keyword = FakeRetriever([make_result(2)])

    hybrid = HybridSearch(semantic, keyword)

    hybrid.search("automata", top_k=5, candidate_k=10)

    assert semantic.last_top_k == 10
    assert keyword.last_top_k == 10


def test_invalid_top_k():
    hybrid = HybridSearch(
        FakeRetriever([]),
        FakeRetriever([])
    )

    with pytest.raises(ValueError):
        hybrid.search("DFA", top_k=0)


def test_invalid_rrf_constant():
    with pytest.raises(ValueError):
        HybridSearch(
            FakeRetriever([]),
            FakeRetriever([]),
            rrf_k=0
        )


def test_invalid_candidate_k():
    hybrid = HybridSearch(
        FakeRetriever([]),
        FakeRetriever([])
    )

    with pytest.raises(ValueError):
        hybrid.search("DFA", candidate_k=0)


def test_get_fused_candidates_returns_full_pool_before_top_k():
    semantic = FakeRetriever([make_result(1), make_result(2), make_result(3)])
    keyword = FakeRetriever([make_result(3), make_result(4)])
    hybrid = HybridSearch(semantic, keyword)

    candidates = hybrid.get_fused_candidates("automata", candidate_k=3)

    assert len(candidates) == 4
    assert all("retriever_ranks" in candidate for candidate in candidates)
