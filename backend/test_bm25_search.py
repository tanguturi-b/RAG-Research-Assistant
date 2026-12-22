
import pytest

from backend.bm25_search import BM25Search, tokenize


@pytest.fixture
def sample_chunks():
    return [
        {
            "document_name": "flat.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "text": "DFA processes strings using deterministic transitions."
        },
        {
            "document_name": "flat.pdf",
            "page_number": 2,
            "chunk_index": 1,
            "text": "NFA uses nondeterministic transitions and epsilon moves."
        },
        {
            "document_name": "flat.pdf",
            "page_number": 3,
            "chunk_index": 2,
            "text": "Moore and Mealy machines are finite state machines."
        }
    ]


def test_tokenization():
    result = tokenize("DFA, NFA and Automata!")

    assert result == ["dfa", "nfa", "automata"]

def test_exact_keyword_retrieval(sample_chunks):
    searcher = BM25Search(sample_chunks)

    results = searcher.search("epsilon transitions")

    assert len(results) > 0
    assert results[0]["chunk"]["chunk_index"] == 1


def test_irrelevant_query_returns_empty(sample_chunks):
    searcher = BM25Search(sample_chunks)

    results = searcher.search("photosynthesis biology")

    assert results == []


def test_top_k_limits_results(sample_chunks):
    searcher = BM25Search(sample_chunks)

    results = searcher.search("finite state machines", top_k=1)

    assert len(results) <= 1


def test_empty_chunks():
    searcher = BM25Search([])

    results = searcher.search("automata")

    assert results == []


def test_empty_query(sample_chunks):
    searcher = BM25Search(sample_chunks)

    results = searcher.search("   ")

    assert results == []


def test_invalid_top_k(sample_chunks):
    searcher = BM25Search(sample_chunks)

    with pytest.raises(ValueError):
        searcher.search("DFA", top_k=0)


def test_scores_are_positive(sample_chunks):
    searcher = BM25Search(sample_chunks)

    results = searcher.search("DFA")

    assert all(result["score"] > 0 for result in results)
