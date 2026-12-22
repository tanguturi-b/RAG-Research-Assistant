
import numpy as np
import pytest

from backend.vector_store import VectorStore


@pytest.fixture
def sample_chunks():
    return [
        {
            "document_name": "paper1.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "text": "Machine learning helps computers learn."
        },
        {
            "document_name": "paper2.pdf",
            "page_number": 3,
            "chunk_index": 1,
            "text": "Deep learning uses neural networks."
        }
    ]


def test_add_chunks(sample_chunks):
    store = VectorStore(dimension=3)

    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ], dtype=np.float32)

    store.add_chunks(sample_chunks, embeddings)

    assert store.index.ntotal == 2
    assert len(store.chunks) == 2


def test_search_returns_most_relevant_chunk(sample_chunks):
    store = VectorStore(dimension=3)

    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ], dtype=np.float32)

    store.add_chunks(sample_chunks, embeddings)

    query = np.array([0.9, 0.1, 0.0], dtype=np.float32)

    results = store.search(query, top_k=2)

    assert len(results) == 2
    assert results[0]["chunk"]["document_name"] == "paper1.pdf"


def test_empty_store_returns_no_results():
    store = VectorStore(dimension=3)

    results = store.search(
        np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )

    assert results == []


def test_invalid_embedding_dimension_raises_error(sample_chunks):
    store = VectorStore(dimension=3)

    invalid_embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0]
    ], dtype=np.float32)

    with pytest.raises(ValueError):
        store.add_chunks(sample_chunks, invalid_embeddings)


def test_mismatched_chunk_count_raises_error():
    store = VectorStore(dimension=3)

    chunks = [
        {"document_name": "paper1.pdf"}
    ]

    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ], dtype=np.float32)

    with pytest.raises(ValueError):
        store.add_chunks(chunks, embeddings)
