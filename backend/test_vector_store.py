import numpy as np
import pytest

from backend.vector_store import VectorStore


def chunk(name):
    return {
        "document_name": name,
        "page_number": 1,
        "chunk_index": 0,
        "text": name,
    }


def test_identical_orthogonal_and_opposite_vectors():
    store = VectorStore(dimension=2)
    chunks = [chunk("identical"), chunk("orthogonal"), chunk("opposite")]
    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
        ],
        dtype=np.float32,
    )
    store.add_chunks(chunks, embeddings)

    results = store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=3)

    assert [result["chunk"]["document_name"] for result in results] == [
        "identical",
        "orthogonal",
        "opposite",
    ]
    assert [result["score"] for result in results] == pytest.approx([1.0, 0.0, -1.0])


def test_correct_ranking_and_scores():
    store = VectorStore(dimension=3)
    store.add_chunks(
        [chunk("z"), chunk("x"), chunk("y")],
        np.array(
            [
                [1.0, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        ),
    )

    results = store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=3)

    assert [result["chunk"]["document_name"] for result in results] == ["z", "x", "y"]
    assert [result["score"] for result in results] == pytest.approx([1.0, 0.5, 0.0])


def test_multiple_additions_are_aligned():
    store = VectorStore(dimension=2)
    store.add_chunks([chunk("first")], np.array([[1.0, 0.0]], dtype=np.float32))
    store.add_chunks(
        [chunk("second"), chunk("third")],
        np.array([[0.0, 1.0], [0.5, 0.5]], dtype=np.float32),
    )

    results = store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=3)

    assert [result["chunk"]["document_name"] for result in results] == [
        "first",
        "third",
        "second",
    ]
    assert len(store.chunks) == 3
    assert store.embeddings.shape == (3, 2)


def test_non_unit_vectors_preserve_inner_product_semantics():
    store = VectorStore(dimension=2)
    store.add_chunks(
        [chunk("large"), chunk("small")],
        np.array([[2.0, 0.0], [1.0, 0.0]], dtype=np.float32),
    )

    results = store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=2)

    assert [result["chunk"]["document_name"] for result in results] == ["large", "small"]
    assert [result["score"] for result in results] == pytest.approx([2.0, 1.0])


def test_invalid_embedding_dimension_raises_error():
    store = VectorStore(dimension=3)

    with pytest.raises(ValueError, match="Embedding dimensions"):
        store.add_chunks(
            [chunk("paper")],
            np.array([[1.0, 0.0]], dtype=np.float32),
        )


def test_mismatched_chunk_count_raises_error():
    store = VectorStore(dimension=3)

    with pytest.raises(ValueError, match="Chunk and embedding counts"):
        store.add_chunks(
            [chunk("paper")],
            np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        )


def test_invalid_query_dimension_raises_error():
    store = VectorStore(dimension=3)
    store.add_chunks(
        [chunk("paper")],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    with pytest.raises(ValueError, match="Query embedding dimension"):
        store.search(np.array([1.0, 0.0], dtype=np.float32))


def test_empty_store_returns_no_results():
    store = VectorStore(dimension=3)

    assert store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32)) == []


def test_top_k_exceeding_stored_chunk_count_returns_all():
    store = VectorStore(dimension=2)
    store.add_chunks(
        [chunk("one"), chunk("two")],
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )

    results = store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=10)

    assert len(results) == 2


def test_deterministic_tie_handling_uses_insertion_order():
    store = VectorStore(dimension=2)
    store.add_chunks(
        [chunk("first"), chunk("second"), chunk("third")],
        np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
    )

    results = store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=3)

    assert [result["chunk"]["document_name"] for result in results] == [
        "first",
        "second",
        "third",
    ]
