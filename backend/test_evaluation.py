from math import log2

import pytest

from backend.evaluation import (
    chunk_identity,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    reciprocal_rank,
    recall_at_k,
)


def result(document_name, page_number, chunk_index, score=1.0):
    return {
        "score": score,
        "chunk": {
            "document_name": document_name,
            "page_number": page_number,
            "chunk_index": chunk_index,
            "text": "synthetic test text",
        },
    }


def test_chunk_identity():
    chunk = {
        "document_name": "a.pdf",
        "page_number": 2,
        "chunk_index": 3,
        "text": "text",
    }
    assert chunk_identity(chunk) == ("a.pdf", 2, 3)


def test_precision_and_recall_at_k():
    relevant_a = ("a.pdf", 1, 0)
    relevant_b = ("b.pdf", 1, 0)
    retrieved = [
        result("a.pdf", 1, 0),
        result("x.pdf", 1, 0),
        result("b.pdf", 1, 0),
    ]

    assert precision_at_k(retrieved, {relevant_a, relevant_b}, 3) == pytest.approx(2 / 3)
    assert recall_at_k(retrieved, {relevant_a, relevant_b}, 3) == pytest.approx(1.0)


def test_precision_with_empty_relevance_and_empty_retrieval():
    assert precision_at_k([], set(), 3) == 0.0
    assert recall_at_k([], set(), 3) == 0.0
    assert precision_at_k([], {("a.pdf", 1, 0)}, 3) == 0.0


def test_precision_at_k_with_fewer_than_k_retrieved_results():
    retrieved = [result("a.pdf", 1, 0)]
    relevant = {("a.pdf", 1, 0)}

    assert precision_at_k(retrieved, relevant, 5) == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("retrieved", "expected"),
    [
        (
            [result("a.pdf", 1, 0)],
            1.0,
        ),
        (
            [
                result("x.pdf", 1, 0),
                result("x.pdf", 1, 1),
                result("x.pdf", 1, 2),
                result("x.pdf", 1, 3),
                result("a.pdf", 1, 0),
            ],
            0.2,
        ),
    ],
)
def test_reciprocal_rank_at_rank_one_and_rank_five(retrieved, expected):
    relevant = {("a.pdf", 1, 0)}

    assert reciprocal_rank(retrieved, relevant) == pytest.approx(expected)


def test_mean_reciprocal_rank():
    first_relevant = ("a.pdf", 1, 0)
    second_relevant = ("b.pdf", 1, 0)
    retrievals = [
        [result("x.pdf", 1, 0), result("a.pdf", 1, 0)],
        [result("b.pdf", 1, 0)],
    ]

    assert mean_reciprocal_rank(
        retrievals,
        [{first_relevant}, {second_relevant}],
    ) == pytest.approx(0.75)


def test_ndcg_binary_and_graded():
    relevant_a = ("a.pdf", 1, 0)
    relevant_b = ("b.pdf", 1, 0)
    retrieved = [result("a.pdf", 1, 0), result("b.pdf", 1, 0), result("x.pdf", 1, 0)]

    assert ndcg_at_k(retrieved, {relevant_a, relevant_b}, 3) == pytest.approx(1.0)

    labels = {relevant_a: 3.0, relevant_b: 1.0}
    retrieved = [result("b.pdf", 1, 0), result("a.pdf", 1, 0)]
    value = ndcg_at_k(retrieved, labels, 2)
    assert 0 < value < 1


def test_ndcg_empty_relevance():
    assert ndcg_at_k([], set(), 3) == 0.0


def test_ndcg_highly_relevant_result_ranked_below_less_relevant_result():
    highly_relevant = ("a.pdf", 1, 0)
    less_relevant = ("b.pdf", 1, 0)
    retrieved = [result("b.pdf", 1, 0), result("a.pdf", 1, 0)]
    labels = {highly_relevant: 3.0, less_relevant: 1.0}

    dcg = 1.0 + (7.0 / log2(3))
    ideal_dcg = 7.0 + (1.0 / log2(3))

    assert ndcg_at_k(retrieved, labels, 2) == pytest.approx(dcg / ideal_dcg)
    assert ndcg_at_k(retrieved, labels, 2) < 1.0


@pytest.mark.parametrize(
    "invalid_labels",
    [
        {("a.pdf", 1, 0): -1.0},
        {("a.pdf", 1, 0): float("nan")},
        {("a.pdf", 1, 0): float("inf")},
        {("a.pdf", 1, 0): "high"},
    ],
)
def test_negative_and_invalid_relevance_grades(invalid_labels):
    retrieved = [result("a.pdf", 1, 0)]

    with pytest.raises((ValueError, TypeError)):
        ndcg_at_k(retrieved, invalid_labels, 1)


@pytest.mark.parametrize("missing_field", ["document_name", "page_number", "chunk_index"])
def test_missing_chunk_metadata(missing_field):
    chunk = {
        "document_name": "a.pdf",
        "page_number": 1,
        "chunk_index": 0,
        "text": "synthetic test text",
    }
    del chunk[missing_field]

    with pytest.raises((KeyError, ValueError)):
        chunk_identity(chunk)


def test_empty_evaluation_dataset():
    assert mean_reciprocal_rank([], []) == 0.0
    assert recall_at_k([], set(), 3) == 0.0
    assert ndcg_at_k([], {}, 3) == 0.0


def test_invalid_k_and_duplicate_results():
    with pytest.raises(ValueError):
        precision_at_k([], set(), 0)

    duplicate = [result("a.pdf", 1, 0), result("a.pdf", 1, 0)]
    with pytest.raises(ValueError):
        precision_at_k(duplicate, {("a.pdf", 1, 0)}, 2)
