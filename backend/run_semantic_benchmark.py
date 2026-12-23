"""Run the research benchmark with ONNX embeddings and the NumPy VectorStore."""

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
from backend.vector_store import VectorStore


CHUNKS_FILE = PROJECT_ROOT / "data" / "benchmark_chunks.jsonl"
QUESTIONS_FILE = PROJECT_ROOT / "data" / "benchmark_questions.json"
RELEVANCE_FILE = PROJECT_ROOT / "data" / "benchmark_relevance.json"
RESULTS_FILE = PROJECT_ROOT / "data" / "semantic_benchmark_results.json"
CUTOFFS = (1, 3, 5)
EXPECTED_CHUNK_COUNT = 322


class BenchmarkDataError(RuntimeError):
    """Raised when benchmark inputs cannot be evaluated safely."""


def load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as source:
            return json.load(source)
    except FileNotFoundError as exc:
        raise BenchmarkDataError(f"Required file is missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise BenchmarkDataError(f"Invalid JSON in {path}: {exc}") from exc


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
    if not chunks:
        raise BenchmarkDataError("The benchmark chunk dataset is empty.")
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
    if not questions:
        raise BenchmarkDataError(f"Questions list in {QUESTIONS_FILE} is empty.")

    seen: set[str] = set()
    for index, question in enumerate(questions, start=1):
        if not isinstance(question, dict):
            raise BenchmarkDataError(
                f"Invalid question record {index} in {QUESTIONS_FILE}: expected an object."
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
            raise BenchmarkDataError(f"Question {question_id} has empty question text.")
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
                f"Invalid relevance record {index} in {RELEVANCE_FILE}: expected an object."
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
            raise BenchmarkDataError(f"Question {question_id} has no relevant chunks.")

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
                    f"Relevant chunk for question {question_id} is missing metadata: {exc}"
                ) from exc
            if identity in identities:
                raise BenchmarkDataError(
                    f"Duplicate relevant chunk identity for question {question_id}: {identity}"
                )
            if identity not in chunk_ids:
                raise BenchmarkDataError(
                    f"Unknown relevant chunk identity for question {question_id}: {identity}"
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
        raise BenchmarkDataError("Embedding output must be a two-dimensional matrix.")
    if matrix.shape[0] != expected_rows:
        raise BenchmarkDataError(
            f"Embedding output has {matrix.shape[0]} rows; expected {expected_rows}."
        )
    if matrix.shape[1] <= 0:
        raise BenchmarkDataError("Embedding output has zero dimensions.")
    if not np.isfinite(matrix).all():
        raise BenchmarkDataError("Embedding output contains non-finite values.")
    return matrix


def result_identity(result: dict[str, Any]) -> tuple[str, int, int]:
    try:
        return chunk_identity(result["chunk"])
    except (KeyError, TypeError, ValueError) as exc:
        raise BenchmarkDataError(f"VectorStore returned an invalid result: {exc}") from exc


def macro_average(question_results: list[dict[str, Any]], metric_name: str) -> dict[str, float]:
    return {
        str(k): (
            sum(result["metrics"][str(k)][metric_name] for result in question_results)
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
    except Exception as exc:
        raise BenchmarkDataError(f"Could not generate benchmark chunk embeddings: {exc}") from exc

    store = VectorStore(dimension=chunk_embeddings.shape[1])
    store.add_chunks(chunks, chunk_embeddings)

    question_results: list[dict[str, Any]] = []
    for question in questions:
        question_id = question["question_id"]
        try:
            query_embeddings = validate_embedding_matrix(
                generate_embeddings([question["question"]]),
                1,
            )
        except Exception as exc:
            raise BenchmarkDataError(
                f"Could not generate embedding for question {question_id}: {exc}"
            ) from exc

        results = store.search(query_embeddings[0], top_k=5)
        relevant = relevance[question_id]
        metrics: dict[str, dict[str, float]] = {}
        for k in CUTOFFS:
            top_k_results = results[:k]
            metrics[str(k)] = {
                "precision": precision_at_k(results, relevant, k),
                "recall": recall_at_k(results, relevant, k),
                "reciprocal_rank": reciprocal_rank(top_k_results, relevant),
                "ndcg": ndcg_at_k(results, relevant, k),
            }

        question_results.append(
            {
                "question_id": question_id,
                "question": question["question"],
                "retrieved_chunks": [result_identity(result) for result in results],
                "semantic_results": [
                    {
                        "rank": rank,
                        "score": result["score"],
                        "chunk": result["chunk"],
                    }
                    for rank, result in enumerate(results, start=1)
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
        "retrieval_method": "semantic",
        "cutoffs": list(CUTOFFS),
        "question_count": len(question_results),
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
        f"Semantic benchmark: {report['question_count']} questions "
        f"(K={', '.join(map(str, report['cutoffs']))})"
    )
    print("\nMacro averages:")
    for k in map(str, report["cutoffs"]):
        values = report["macro_average"]
        print(
            f"K={k}: "
            f"Precision={values['precision'][k]:.4f}, "
            f"Recall={values['recall'][k]:.4f}, "
            f"RR={values['reciprocal_rank'][k]:.4f}, "
            f"nDCG={values['ndcg'][k]:.4f}"
        )

    print("\nIndividual questions:")
    for result in report["individual_results"]:
        metric_text = "; ".join(
            f"K={k}: P={result['metrics'][k]['precision']:.4f}, "
            f"R={result['metrics'][k]['recall']:.4f}, "
            f"RR={result['metrics'][k]['reciprocal_rank']:.4f}, "
            f"N={result['metrics'][k]['ndcg']:.4f}"
            for k in map(str, report["cutoffs"])
        )
        print(f"{result['question_id']}: {metric_text}")


def main() -> int:
    try:
        report = run_benchmark()
        write_report(report)
    except BenchmarkDataError as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 1

    print_summary(report)
    print(f"\nWrote {RESULTS_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
