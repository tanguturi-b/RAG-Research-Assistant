"""Run the hybrid benchmark with a final ONNX cross-encoder reranking step."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.embeddings import generate_embeddings
from backend.evaluation import (
    chunk_identity,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from backend.reranker import Reranker
from backend.retrieval_service import RetrievalService
from backend.vector_store import VectorStore


CHUNKS_FILE = PROJECT_ROOT / "data" / "benchmark_chunks.jsonl"
QUESTIONS_FILE = PROJECT_ROOT / "data" / "benchmark_questions.json"
RELEVANCE_FILE = PROJECT_ROOT / "data" / "benchmark_relevance.json"
RESULTS_FILE = PROJECT_ROOT / "data" / "reranked_benchmark_results.json"
RERANKER_DIR = PROJECT_ROOT / "models" / "ms-marco-MiniLM-L6-v2"
CUTOFFS = (1, 3, 5)
CANDIDATE_K = 20
RERANKER_TOP_K = 5
RERANKER_BATCH_SIZE = 8
EXPECTED_CHUNK_COUNT = 322
EXPECTED_QUESTION_COUNT = 12
MODEL_NAME = "temsa/ms-marco-MiniLM-L-6-v2-onnx-cpu-qint8"


class BenchmarkDataError(RuntimeError):
    """Raised when reranked benchmark inputs cannot be evaluated safely."""


def load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as source:
            return json.load(source)
    except FileNotFoundError as exc:
        raise BenchmarkDataError(f"Required file is missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise BenchmarkDataError(f"Invalid JSON in {path}: {exc}") from exc
    except OSError as exc:
        raise BenchmarkDataError(f"Could not read {path}: {exc}") from exc


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise BenchmarkDataError(f"Required file is missing: {path}")

    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise BenchmarkDataError(
                        f"Invalid JSON in {path} at line {line_number}: {exc}"
                    ) from exc
                if not isinstance(record, dict):
                    raise BenchmarkDataError(
                        f"Invalid JSONL record in {path} at line {line_number}: "
                        "expected an object"
                    )
                records.append(record)
    except OSError as exc:
        raise BenchmarkDataError(f"Could not read {path}: {exc}") from exc
    return records


def validate_chunks(chunks: list[dict[str, Any]]) -> None:
    if len(chunks) != EXPECTED_CHUNK_COUNT:
        raise BenchmarkDataError(
            f"Expected {EXPECTED_CHUNK_COUNT} benchmark chunks, found {len(chunks)}."
        )

    identities: set[tuple[str, int, int]] = set()
    for index, chunk in enumerate(chunks, start=1):
        try:
            identity = chunk_identity(chunk)
        except (KeyError, TypeError, ValueError) as exc:
            raise BenchmarkDataError(
                f"Invalid chunk record {index} in {CHUNKS_FILE}: {exc}"
            ) from exc
        if identity in identities:
            raise BenchmarkDataError(
                f"Duplicate chunk identity in {CHUNKS_FILE}: {identity}"
            )
        identities.add(identity)
        if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
            raise BenchmarkDataError(
                f"Chunk record {index} in {CHUNKS_FILE} has empty text."
            )


def validate_questions(document: Any) -> list[dict[str, Any]]:
    if not isinstance(document, dict) or not isinstance(document.get("questions"), list):
        raise BenchmarkDataError(
            f"Invalid questions document in {QUESTIONS_FILE}: expected an object."
        )

    questions = document["questions"]
    if len(questions) != EXPECTED_QUESTION_COUNT:
        raise BenchmarkDataError(
            f"Expected {EXPECTED_QUESTION_COUNT} benchmark questions, "
            f"found {len(questions)}."
        )

    seen: set[str] = set()
    for index, question in enumerate(questions, start=1):
        if not isinstance(question, dict):
            raise BenchmarkDataError(
                f"Invalid question record {index} in {QUESTIONS_FILE}: "
                "expected an object."
            )
        question_id = question.get("question_id")
        text = question.get("question")
        if not isinstance(question_id, str) or not question_id:
            raise BenchmarkDataError(f"Invalid question_id in question record {index}.")
        if question_id in seen:
            raise BenchmarkDataError(
                f"Duplicate question_id in {QUESTIONS_FILE}: {question_id}"
            )
        if not isinstance(text, str) or not text.strip():
            raise BenchmarkDataError(
                f"Question {question_id} has empty question text."
            )
        seen.add(question_id)
    return questions


def validate_relevance(
    document: Any,
    questions: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
) -> dict[str, set[tuple[str, int, int]]]:
    if not isinstance(document, list):
        raise BenchmarkDataError(
            f"Invalid relevance document in {RELEVANCE_FILE}: expected a list."
        )

    question_ids = {question["question_id"] for question in questions}
    chunk_ids = {chunk_identity(chunk) for chunk in chunks}
    relevance_by_id: dict[str, set[tuple[str, int, int]]] = {}

    for index, label in enumerate(document, start=1):
        if not isinstance(label, dict):
            raise BenchmarkDataError(
                f"Invalid relevance record {index} in {RELEVANCE_FILE}: "
                "expected an object."
            )
        question_id = label.get("question_id")
        if question_id not in question_ids:
            raise BenchmarkDataError(
                f"Unknown question_id in {RELEVANCE_FILE}: {question_id}"
            )
        if question_id in relevance_by_id:
            raise BenchmarkDataError(
                f"Duplicate relevance entry in {RELEVANCE_FILE}: {question_id}"
            )
        if label.get("needs_manual_review") is not False:
            raise BenchmarkDataError(
                f"Question {question_id} requires manual review or has an "
                "invalid needs_manual_review value."
            )

        relevant_chunks = label.get("relevant_chunks")
        if not isinstance(relevant_chunks, list) or not relevant_chunks:
            raise BenchmarkDataError(
                f"Question {question_id} has no relevant chunks."
            )

        identities: set[tuple[str, int, int]] = set()
        for chunk in relevant_chunks:
            if not isinstance(chunk, dict):
                raise BenchmarkDataError(
                    f"Invalid relevant chunk for question {question_id}."
                )
            try:
                identity = (
                    chunk["document_name"],
                    chunk["page_number"],
                    chunk["chunk_index"],
                )
            except KeyError as exc:
                raise BenchmarkDataError(
                    f"Relevant chunk for question {question_id} is missing "
                    f"metadata: {exc}"
                ) from exc
            if identity in identities:
                raise BenchmarkDataError(
                    f"Duplicate relevant chunk identity for question "
                    f"{question_id}: {identity}"
                )
            if identity not in chunk_ids:
                raise BenchmarkDataError(
                    f"Unknown relevant chunk identity for question "
                    f"{question_id}: {identity}"
                )
            identities.add(identity)
        relevance_by_id[question_id] = identities

    missing = question_ids - set(relevance_by_id)
    extra = set(relevance_by_id) - question_ids
    if missing or extra:
        raise BenchmarkDataError(
            "Question/relevance mismatch; missing relevance entries: "
            f"{sorted(missing)}; extra entries: {sorted(extra)}"
        )
    return relevance_by_id


def validate_embedding_matrix(embeddings: Any, expected_rows: int) -> Any:
    import numpy as np

    matrix = np.asarray(embeddings)
    if matrix.ndim != 2:
        raise BenchmarkDataError(
            "Embedding output must be a two-dimensional matrix."
        )
    if matrix.shape[0] != expected_rows:
        raise BenchmarkDataError(
            f"Embedding output has {matrix.shape[0]} rows; "
            f"expected {expected_rows}."
        )
    if matrix.shape[1] <= 0:
        raise BenchmarkDataError("Embedding output has zero dimensions.")
    if not np.isfinite(matrix).all():
        raise BenchmarkDataError(
            "Embedding output contains non-finite values."
        )
    return matrix


def validate_reranked_results(
    results: Any,
    question_id: str,
) -> list[dict[str, Any]]:
    import math
    from numbers import Real

    if not isinstance(results, list):
        raise BenchmarkDataError(
            f"Reranked output for {question_id} must be a list."
        )

    validated = []
    seen = set()
    for index, result in enumerate(results):
        if not isinstance(result, dict):
            raise BenchmarkDataError(
                f"Reranked result {index} for {question_id} must be a dictionary."
            )
        chunk = result.get("chunk")
        if not isinstance(chunk, dict):
            raise BenchmarkDataError(
                f"Reranked result {index} for {question_id} has no usable chunk."
            )
        try:
            identity = chunk_identity(chunk)
        except (KeyError, TypeError, ValueError) as exc:
            raise BenchmarkDataError(
                f"Reranked result {index} for {question_id} has invalid chunk "
                f"identity: {exc}"
            ) from exc
        if identity in seen:
            raise BenchmarkDataError(
                f"Reranked result {index} for {question_id} duplicates {identity}."
            )
        seen.add(identity)

        score = result.get("reranker_score")
        if (
            isinstance(score, bool)
            or not isinstance(score, Real)
            or not math.isfinite(float(score))
        ):
            raise BenchmarkDataError(
                f"Reranked result {index} for {question_id} has invalid "
                "reranker_score."
            )
        validated.append(result)
    return validated


def result_identity(result: dict[str, Any]) -> tuple[str, int, int]:
    try:
        return chunk_identity(result["chunk"])
    except (KeyError, TypeError, ValueError) as exc:
        raise BenchmarkDataError(
            f"Reranked output contains an invalid chunk: {exc}"
        ) from exc


def macro_average(
    question_results: list[dict[str, Any]],
    metric_name: str,
) -> dict[str, float]:
    return {
        str(k): (
            sum(
                result["metrics"][str(k)][metric_name]
                for result in question_results
            )
            / len(question_results)
            if question_results
            else 0.0
        )
        for k in CUTOFFS
    }


def run_benchmark() -> dict[str, Any]:
    chunks = load_jsonl(CHUNKS_FILE)
    validate_chunks(chunks)
    questions = validate_questions(load_json(QUESTIONS_FILE))
    relevance = validate_relevance(load_json(RELEVANCE_FILE), questions, chunks)

    try:
        chunk_embeddings = validate_embedding_matrix(
            generate_embeddings([chunk["text"] for chunk in chunks]),
            len(chunks),
        )
    except (RuntimeError, OSError, ValueError) as exc:
        raise BenchmarkDataError(
            f"Could not generate benchmark chunk embeddings: {exc}"
        ) from exc

    vector_store = VectorStore(dimension=chunk_embeddings.shape[1])
    vector_store.add_chunks(chunks, chunk_embeddings)

    try:
        reranker = Reranker(RERANKER_DIR)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        raise BenchmarkDataError(f"Could not load reranker model: {exc}") from exc

    retrieval_service = RetrievalService(
        vector_store,
        generate_embeddings,
        reranker=reranker,
    )
    retrieval_service.refresh()

    question_results: list[dict[str, Any]] = []
    for question in questions:
        question_id = question["question_id"]
        try:
            reranked_results = retrieval_service.reranked_search(
                question["question"],
                top_k=RERANKER_TOP_K,
                candidate_k=CANDIDATE_K,
                reranker_batch_size=RERANKER_BATCH_SIZE,
            )
        except (RuntimeError, ValueError, TypeError) as exc:
            raise BenchmarkDataError(
                f"Reranking failed for question {question_id}: {exc}"
            ) from exc

        reranked_results = validate_reranked_results(
            reranked_results,
            question_id,
        )
        relevant = relevance[question_id]
        metrics: dict[str, dict[str, float]] = {}
        for k in CUTOFFS:
            top_k_results = reranked_results[:k]
            metrics[str(k)] = {
                "precision": precision_at_k(reranked_results, relevant, k),
                "recall": recall_at_k(reranked_results, relevant, k),
                "reciprocal_rank": reciprocal_rank(top_k_results, relevant),
                "ndcg": ndcg_at_k(reranked_results, relevant, k),
            }

        question_results.append(
            {
                "question_id": question_id,
                "question": question["question"],
                "retrieved_chunks": [
                    result_identity(result)
                    for result in reranked_results
                ],
                "reranked_results": [
                    {
                        "rank": rank,
                        "identity": list(result_identity(result)),
                        "score": result.get("score"),
                        "reranker_score": result["reranker_score"],
                        "retriever_ranks": result.get("retriever_ranks", {}),
                        "chunk": result["chunk"],
                    }
                    for rank, result in enumerate(reranked_results, start=1)
                ],
                "metrics": metrics,
            }
        )

    macro = {
        "precision": macro_average(question_results, "precision"),
        "recall": macro_average(question_results, "recall"),
        "reciprocal_rank": macro_average(question_results, "reciprocal_rank"),
        "ndcg": macro_average(question_results, "ndcg"),
    }
    return {
        "benchmark_name": "Hybrid Retrieval + ONNX Cross-Encoder Reranking",
        "retrieval_method": "Hybrid BM25 + Semantic + RRF + ONNX reranker",
        "model_name": MODEL_NAME,
        "model_directory": str(RERANKER_DIR),
        "corpus_chunk_count": len(chunks),
        "question_count": len(question_results),
        "cutoffs": list(CUTOFFS),
        "candidate_k": CANDIDATE_K,
        "reranker_top_k": RERANKER_TOP_K,
        "reranker_batch_size": RERANKER_BATCH_SIZE,
        "individual_results": question_results,
        "macro_average": macro,
    }


def write_report(report: dict[str, Any]) -> None:
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = RESULTS_FILE.with_suffix(".json.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as output:
            json.dump(report, output, ensure_ascii=False, indent=2)
            output.write("\n")
        temporary.replace(RESULTS_FILE)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise BenchmarkDataError(
            f"Could not write benchmark results to {RESULTS_FILE}: {exc}"
        ) from exc


def print_summary(report: dict[str, Any]) -> None:
    print(
        f"Reranked benchmark: {report['question_count']} questions "
        f"(K={', '.join(map(str, report['cutoffs']))})"
    )
    for k in map(str, report["cutoffs"]):
        values = report["macro_average"]
        print(
            f"K={k}: "
            f"Precision={values['precision'][k]:.4f}, "
            f"Recall={values['recall'][k]:.4f}, "
            f"RR={values['reciprocal_rank'][k]:.4f}, "
            f"nDCG={values['ndcg'][k]:.4f}"
        )


def main() -> int:
    try:
        report = run_benchmark()
        write_report(report)
    except BenchmarkDataError as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 1

    print_summary(report)
    print(f"Wrote {RESULTS_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
