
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
