"""Standalone information-retrieval evaluation metrics.

The module has no dependencies on the application's search or API code.  A
chunk is identified by ``(document_name, page_number, chunk_index)``.
Relevance labels can be supplied either as a collection of relevant identities
for binary evaluation or as a mapping of identities to numeric grades.
"""

from collections.abc import Iterable, Mapping, Sequence
from math import isfinite, log2
from numbers import Real
from typing import Any, Dict, List, Set, Tuple, Union


ChunkIdentity = Tuple[str, int, int]
RetrievedResult = Mapping[str, Any]
BinaryLabels = Union[Iterable[ChunkIdentity], Mapping[ChunkIdentity, Real]]
GradedLabels = Union[Iterable[ChunkIdentity], Mapping[ChunkIdentity, Real]]


def chunk_identity(chunk: Mapping[str, Any]) -> ChunkIdentity:
    """Return the stable identity for a chunk mapping."""

    required = ("document_name", "page_number", "chunk_index")
    missing = [field for field in required if field not in chunk]
    if missing:
        raise ValueError("chunk is missing required fields: " + ", ".join(missing))

    document_name = chunk["document_name"]
    page_number = chunk["page_number"]
    chunk_index = chunk["chunk_index"]

    if not isinstance(document_name, str) or not document_name:
        raise ValueError("document_name must be a non-empty string")
    if isinstance(page_number, bool) or not isinstance(page_number, int) or page_number < 0:
        raise TypeError("page_number must be a non-negative integer")
    if isinstance(chunk_index, bool) or not isinstance(chunk_index, int) or chunk_index < 0:
        raise TypeError("chunk_index must be a non-negative integer")

    return (document_name, page_number, chunk_index)


def chunk_identity_from_result(result: RetrievedResult) -> ChunkIdentity:
    """Return the stable identity for a retrieved-result mapping."""

    if "chunk" not in result:
        raise ValueError("retrieved result is missing 'chunk'")
    chunk = result["chunk"]
    if not isinstance(chunk, Mapping):
        raise TypeError("retrieved result 'chunk' must be a mapping")

    if "score" not in result:
        raise ValueError("retrieved result is missing 'score'")
    score = result["score"]
    if isinstance(score, bool) or not isinstance(score, Real):
        raise TypeError("retrieved result 'score' must be numeric")
    if not isfinite(float(score)):
        raise ValueError("retrieved result 'score' must be finite")

    return chunk_identity(chunk)


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer")
    if k <= 0:
        raise ValueError("k must be greater than zero")


def _validate_identity(identity: Any) -> ChunkIdentity:
    if not isinstance(identity, tuple) or len(identity) != 3:
        raise TypeError("chunk identities must be (document_name, page_number, chunk_index) tuples")

    document_name, page_number, chunk_index = identity
    if not isinstance(document_name, str) or not document_name:
        raise ValueError("document_name must be a non-empty string")
    if isinstance(page_number, bool) or not isinstance(page_number, int) or page_number < 0:
        raise TypeError("page_number must be a non-negative integer")
    if isinstance(chunk_index, bool) or not isinstance(chunk_index, int) or chunk_index < 0:
        raise TypeError("chunk_index must be a non-negative integer")
    return identity


def _binary_grades(labels: BinaryLabels) -> Dict[ChunkIdentity, float]:
    if isinstance(labels, Mapping):
        grades: Dict[ChunkIdentity, float] = {}
        for raw_identity, raw_grade in labels.items():
            identity = _validate_identity(raw_identity)
            if isinstance(raw_grade, bool):
                grade = 1.0 if raw_grade else 0.0
            elif isinstance(raw_grade, Real):
                grade = float(raw_grade)
                if not isfinite(grade) or grade < 0:
                    raise ValueError("relevance grades must be finite and non-negative")
            else:
                raise TypeError("relevance grades must be numeric or booleans")
            grades[identity] = grade
        return grades

    if isinstance(labels, (str, bytes)):
        raise TypeError("relevance labels must be a mapping or iterable of chunk identities")

    grades = {}
    try:
        identities = iter(labels)
    except TypeError as exc:
        raise TypeError("relevance labels must be a mapping or iterable of chunk identities") from exc
    for raw_identity in identities:
        grades[_validate_identity(raw_identity)] = 1.0
    return grades


def _graded_grades(labels: GradedLabels) -> Dict[ChunkIdentity, float]:
    return _binary_grades(labels)


def _retrieved_prefix(results: Sequence[RetrievedResult], k: int) -> List[ChunkIdentity]:
    if not isinstance(results, Sequence) or isinstance(results, (str, bytes)):
        raise TypeError("retrieved results must be a sequence")
    identities: List[ChunkIdentity] = []
    seen: Set[ChunkIdentity] = set()
    for result in results:
        if not isinstance(result, Mapping):
            raise TypeError("each retrieved result must be a mapping")
        identity = chunk_identity_from_result(result)
        if identity in seen:
            raise ValueError("retrieved results contain duplicate chunk identities")
        seen.add(identity)
        if len(identities) < k:
            identities.append(identity)
    return identities


def precision_at_k(
    retrieved_results: Sequence[RetrievedResult],
    relevance_labels: BinaryLabels,
    k: int,
) -> float:
    """Calculate Precision@K for one query.

    The denominator is K. If fewer than K results are retrieved, the
    denominator remains K, following the standard Precision@K convention.
    """

    _validate_k(k)
    grades = _binary_grades(relevance_labels)
    relevant = {identity for identity, grade in grades.items() if grade > 0}
    retrieved = _retrieved_prefix(retrieved_results, k)
    if not relevant:
        return 0.0
    return sum(identity in relevant for identity in retrieved) / k


def recall_at_k(
    retrieved_results: Sequence[RetrievedResult],
    relevance_labels: BinaryLabels,
    k: int,
) -> float:
    """Calculate Recall@K for one query."""

    _validate_k(k)
    grades = _binary_grades(relevance_labels)
    relevant = {identity for identity, grade in grades.items() if grade > 0}
    retrieved = _retrieved_prefix(retrieved_results, k)
    if not relevant:
        return 0.0
    return sum(identity in relevant for identity in retrieved) / len(relevant)


def reciprocal_rank(
    retrieved_results: Sequence[RetrievedResult],
    relevance_labels: BinaryLabels,
) -> float:
    """Calculate reciprocal rank for one query."""

    grades = _binary_grades(relevance_labels)
    relevant = {identity for identity, grade in grades.items() if grade > 0}
    retrieved = _retrieved_prefix(retrieved_results, len(retrieved_results))
    if not relevant:
        return 0.0
    for rank, identity in enumerate(retrieved, start=1):
        if identity in relevant:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(
    retrievals: Sequence[Sequence[RetrievedResult]],
    relevance_label_sets: Sequence[BinaryLabels],
) -> float:
    """Calculate mean reciprocal rank over questions.

    ``retrievals`` and ``relevance_label_sets`` must have the same length,
    with entries paired in question order.
    """

    if not isinstance(retrievals, Sequence) or isinstance(retrievals, (str, bytes)):
        raise TypeError("retrievals must be a sequence")
    if not isinstance(relevance_label_sets, Sequence) or isinstance(relevance_label_sets, (str, bytes)):
        raise TypeError("relevance_label_sets must be a sequence")
    if len(retrievals) != len(relevance_label_sets):
        raise ValueError("retrievals and relevance_label_sets must have equal lengths")
    if not retrievals:
        return 0.0

    ranks = [
        reciprocal_rank(results, labels)
        for results, labels in zip(retrievals, relevance_label_sets)
    ]
    return sum(ranks) / len(ranks)


def _gain(grade: float) -> float:
    try:
        gain = (2.0 ** grade) - 1.0
    except OverflowError as exc:
        raise ValueError("relevance grade is too large") from exc
    if not isfinite(gain):
        raise ValueError("relevance grade is too large")
    return gain


def ndcg_at_k(
    retrieved_results: Sequence[RetrievedResult],
    relevance_labels: GradedLabels,
    k: int,
) -> float:
    """Calculate normalized discounted cumulative gain at K.

    Graded gains use ``2^grade - 1``. Iterable identities are treated as
    binary labels with grade 1. Negative, non-finite, and non-numeric grades
    are rejected.
    """

    _validate_k(k)
    grades = _graded_grades(relevance_labels)
    if not grades or not any(grade > 0 for grade in grades.values()):
        return 0.0

    retrieved = _retrieved_prefix(retrieved_results, k)
    dcg = sum(
        _gain(grades.get(identity, 0.0)) / log2(rank + 1)
        for rank, identity in enumerate(retrieved, start=1)
    )

    ideal_grades = sorted((grade for grade in grades.values() if grade > 0), reverse=True)[:k]
    ideal_dcg = sum(
        _gain(grade) / log2(rank + 1)
        for rank, grade in enumerate(ideal_grades, start=1)
    )
    if ideal_dcg <= 0:
        return 0.0
    return dcg / ideal_dcg
