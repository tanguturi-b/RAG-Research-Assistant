"""Backend Retrieval Lab service for side-by-side comparison and benchmarks.

This module isolates benchmark corpus indexing from the live database and
in-memory VectorStore, executes all retrieval methods over a consistent
candidate pool with accurate latency tracking, and guards shared ONNX and
tokenizer inference with explicit leaf locks.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import time
from pathlib import Path
from numbers import Real
from threading import RLock
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from backend.bm25_search import BM25Search
from backend.config import (
    DATA_DIR,
    DEFAULT_CANDIDATE_K as CONFIG_DEFAULT_CANDIDATE_K,
    EMBEDDING_BATCH_SIZE as CONFIG_EMBEDDING_BATCH_SIZE,
    RERANKER_BATCH_SIZE as CONFIG_RERANKER_BATCH_SIZE,
)
from backend.hybrid_search import HybridSearch
from backend.retrieval_service import RetrievalService
from backend.vector_store import VectorStore


logger = logging.getLogger(__name__)


DEFAULT_TOP_K = 5
DEFAULT_CANDIDATE_K = CONFIG_DEFAULT_CANDIDATE_K
DEFAULT_RERANKER_BATCH_SIZE = CONFIG_RERANKER_BATCH_SIZE
DEFAULT_RRF_K = 60
DEFAULT_BENCHMARK_EMBED_BATCH_SIZE = CONFIG_EMBEDDING_BATCH_SIZE

_BENCHMARK_REPORTS_CACHE: dict[Path, tuple[tuple[Any, ...], dict[str, Any]]] = {}
_BENCHMARK_REPORTS_CACHE_LOCK = RLock()

METHOD_ORDER = ("bm25", "semantic", "hybrid_rrf", "reranked")

METHOD_LABELS = {
    "bm25": "BM25",
    "semantic": "Semantic",
    "hybrid_rrf": "Hybrid RRF",
    "reranked": "Hybrid + Cross-Encoder",
}

SCORE_TYPES = {
    "bm25": "bm25",
    "semantic": "dot_product",
    "hybrid_rrf": "rrf",
    "reranked": "cross_encoder_logit",
}

SCORE_DESCRIPTIONS = {
    "bm25": (
        "Okapi BM25 lexical relevance score (unbounded, >= 0; higher is better)."
    ),
    "semantic": (
        "Dot product between query and chunk embeddings. "
        "For L2-normalized embeddings, normalized dot product is equivalent to cosine similarity."
    ),
    "hybrid_rrf": (
        "Reciprocal Rank Fusion score computed as sum(1 / (rrf_k + rank)) "
        "across semantic and BM25 candidate rankings."
    ),
    "reranked": (
        "Raw MS-MARCO MiniLM ONNX cross-encoder logit "
        "(can be negative or positive; higher indicates stronger relevance)."
    ),
}

BENCHMARK_REPORT_SPECS = {
    "bm25": ("bm25_benchmark_results.json", "bm25_results"),
    "semantic": ("semantic_benchmark_results.json", "semantic_results"),
    "hybrid_rrf": ("hybrid_benchmark_results.json", "hybrid_results"),
    "reranked": ("reranked_benchmark_results.json", "reranked_results"),
}

SAFE_REPORT_METADATA_KEYS = (
    "benchmark_name",
    "retrieval_method",
    "model_name",
    "corpus_chunk_count",
    "candidate_k",
    "reranker_top_k",
    "reranker_batch_size",
)


class RetrievalLabError(RuntimeError):
    """Base error for Retrieval Lab operations."""


class CorpusEmptyError(RetrievalLabError):
    """Raised when a selected corpus has no indexed chunks."""


class BenchmarkUnavailableError(RetrievalLabError):
    """Raised when required benchmark corpus or report files are missing or invalid."""


class BenchmarkQuestionNotFoundError(RetrievalLabError):
    """Raised when a requested benchmark question_id does not exist."""


def _is_valid_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _round_ms(elapsed_seconds: float) -> float:
    return round(max(0.0, elapsed_seconds) * 1000.0, 3)


def _to_finite_float(value: Any, field_name: str = "score") -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field_name} must be a finite real number.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite.")
    return numeric


def _safe_display_identity(chunk: Mapping[str, Any] | None) -> list[Any]:
    if not isinstance(chunk, Mapping):
        return [None, None, None]
    return [
        chunk.get("document_name"),
        chunk.get("page_number"),
        chunk.get("chunk_index"),
    ]


def chunk_identity_tuple(chunk: Mapping[str, Any]) -> tuple[Any, Any, Any, Any, str]:
    """Return the stable identity tuple aligned with HybridSearch._chunk_key."""

    if not isinstance(chunk, Mapping):
        raise TypeError("chunk must be a mapping.")
    raw_text = chunk.get("text", "")
    text = raw_text if isinstance(raw_text, str) else str(raw_text)
    return (
        chunk.get("document_id"),
        chunk.get("document_name"),
        chunk.get("page_number"),
        chunk.get("chunk_index"),
        text,
    )


def chunk_identity_key(chunk: Mapping[str, Any]) -> str:
    """Return a deterministic JSON-safe SHA-256 key for a chunk identity tuple."""

    identity = chunk_identity_tuple(chunk)
    payload = json.dumps(identity, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_chunk(chunk: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Normalize live and benchmark chunk mappings safely with optional fields."""

    if not isinstance(chunk, Mapping):
        return None
    raw_text = chunk.get("text", "")
    text = raw_text if isinstance(raw_text, str) else str(raw_text)
    return {
        "chunk_id": chunk.get("chunk_id"),
        "document_id": chunk.get("document_id"),
        "document_name": chunk.get("document_name"),
        "document_filename": chunk.get("document_filename"),
        "page_number": chunk.get("page_number"),
        "chunk_index": chunk.get("chunk_index"),
        "section_title": chunk.get("section_title"),
        "section_type": chunk.get("section_type"),
        "unit": chunk.get("unit"),
        "text": text,
    }


def deduplicate_results(
    results: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate retrieved results by chunk identity, keeping first occurrence."""

    unique: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any, Any, Any, str]] = set()
    removed = 0
    for result in results:
        if not isinstance(result, Mapping):
            continue
        chunk = result.get("chunk")
        if not isinstance(chunk, Mapping):
            continue
        key = chunk_identity_tuple(chunk)
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        unique.append(dict(result))
    return unique, removed


def detect_duplicate_corpus_identities(
    chunks: Sequence[Mapping[str, Any]],
) -> tuple[int, bool]:
    """Count duplicate (document_name, page_number, chunk_index) entries in a corpus."""

    seen: set[tuple[Any, Any, Any]] = set()
    duplicate_count = 0
    for chunk in chunks:
        if not isinstance(chunk, Mapping):
            continue
        display_key = (
            chunk.get("document_name"),
            chunk.get("page_number"),
            chunk.get("chunk_index"),
        )
        if display_key in seen:
            duplicate_count += 1
        else:
            seen.add(display_key)
    return duplicate_count, duplicate_count > 0


def fuse_candidates(
    semantic_results: Sequence[Mapping[str, Any]],
    bm25_results: Sequence[Mapping[str, Any]],
    *,
    rrf_k: int = DEFAULT_RRF_K,
) -> tuple[list[dict[str, Any]], int, int]:
    """Fuse semantic and BM25 rankings with RRF while tracking per-source metadata."""

    if not _is_valid_int(rrf_k) or rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")

    fused: dict[tuple[Any, Any, Any, Any, str], dict[str, Any]] = {}
    raw_entries = 0

    for retriever_name, results in (
        ("semantic", semantic_results),
        ("keyword", bm25_results),
    ):
        seen_in_retriever: set[tuple[Any, Any, Any, Any, str]] = set()
        for rank, result in enumerate(results, start=1):
            if not isinstance(result, Mapping):
                continue
            chunk = result.get("chunk")
            if not isinstance(chunk, Mapping):
                continue
            raw_entries += 1
            key = chunk_identity_tuple(chunk)
            if key in seen_in_retriever:
                continue
            seen_in_retriever.add(key)

            raw_score = result.get("score")
            numeric_score = None
            if (
                not isinstance(raw_score, bool)
                and isinstance(raw_score, Real)
                and math.isfinite(float(raw_score))
            ):
                numeric_score = float(raw_score)

            if key not in fused:
                fused[key] = {
                    "score": 0.0,
                    "chunk": dict(chunk),
                    "retriever_ranks": {},
                    "semantic_score": None,
                    "bm25_score": None,
                }

            fused[key]["score"] += 1.0 / (rrf_k + rank)
            fused[key]["retriever_ranks"][retriever_name] = rank
            if retriever_name == "semantic":
                fused[key]["semantic_score"] = numeric_score
            else:
                fused[key]["bm25_score"] = numeric_score

    ranked = sorted(
        fused.values(),
        key=lambda item: item["score"],
        reverse=True,
    )
    duplicates_removed = max(0, raw_entries - len(ranked))
    return ranked, raw_entries, duplicates_removed


def load_benchmark_chunks(chunks_path: str | Path) -> list[dict[str, Any]]:
    """Load benchmark chunk records from a JSONL file without touching live state."""

    path = Path(chunks_path)
    if not path.is_file():
        raise BenchmarkUnavailableError(
            f"Benchmark chunks file not found: {path.name}"
        )

    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    logger.exception(
                        "Invalid JSON in benchmark chunks file %s at line %d",
                        path.name,
                        line_number,
                    )
                    raise BenchmarkUnavailableError(
                        "Benchmark chunk dataset contains invalid JSON."
                    ) from exc
                if not isinstance(record, dict):
                    raise BenchmarkUnavailableError(
                        f"Invalid record in {path.name} at line {line_number}: expected an object."
                    )
                text = record.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise BenchmarkUnavailableError(
                        f"Chunk record {line_number} in {path.name} has empty text."
                    )
                records.append(record)
    except OSError as exc:
        logger.exception("Could not read benchmark chunks file %s", path.name)
        raise BenchmarkUnavailableError(
            "Benchmark chunk dataset could not be read."
        ) from exc

    if not records:
        raise BenchmarkUnavailableError(
            f"Benchmark chunks file {path.name} is empty."
        )
    return records


def _load_json_file(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as source:
        return json.load(source)


def _safe_report_metadata(report: Mapping[str, Any]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for key in SAFE_REPORT_METADATA_KEYS:
        if key in report:
            metadata[key] = report[key]
    return metadata


def _extract_model_dir_name(reranker: Any) -> str | None:
    if reranker is None:
        return None
    model_dir = getattr(reranker, "model_dir", None)
    if model_dir is None:
        return None
    try:
        name = Path(model_dir).name
    except (TypeError, ValueError):
        return None
    return name or None


def _check_reranker_status(reranker: Any) -> tuple[bool, str, str | None]:
    if reranker is None:
        return (
            False,
            "unavailable",
            "Cross-encoder reranker is not loaded or configured.",
        )
    if not callable(getattr(reranker, "rerank", None)):
        return (
            False,
            "unavailable",
            "Configured reranker does not provide a callable rerank method.",
        )
    return True, "available", None


def _validate_reranked_output(
    reranked_results: Any,
    unique_candidates: Sequence[Mapping[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    if not isinstance(reranked_results, list):
        raise ValueError("reranker output must be a list.")

    valid_candidate_keys = {
        chunk_identity_tuple(candidate["chunk"])
        for candidate in unique_candidates
    }
    validated: list[dict[str, Any]] = []
    returned_keys: set[tuple[Any, Any, Any, Any, str]] = set()

    for index, result in enumerate(reranked_results):
        if not isinstance(result, Mapping):
            raise ValueError(f"result {index} must be a dictionary.")
        chunk = result.get("chunk")
        if not isinstance(chunk, Mapping):
            raise ValueError(f"result {index} has no usable chunk.")
        text = chunk.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"result {index} has no usable chunk text.")
        result_key = chunk_identity_tuple(chunk)
        if result_key not in valid_candidate_keys:
            raise ValueError(f"result {index} contains an unknown chunk.")
        if result_key in returned_keys:
            raise ValueError(f"result {index} duplicates a chunk.")
        returned_keys.add(result_key)

        reranker_score = result.get("reranker_score")
        _to_finite_float(reranker_score, f"result {index} reranker_score")
        validated.append(dict(result))

    expected_count = min(top_k, len(unique_candidates))
    if len(validated) < expected_count:
        raise ValueError(
            f"reranker output count ({len(validated)}) is smaller than expected ({expected_count})."
        )
    return validated[:expected_count]


def _build_benchmark_chunk_lookup(
    data_dir: Path,
) -> tuple[dict[tuple[Any, Any, Any], dict[str, Any]], int | None, str | None]:
    chunks_path = data_dir / "benchmark_chunks.jsonl"
    try:
        chunks = load_benchmark_chunks(chunks_path)
    except BenchmarkUnavailableError as exc:
        return {}, None, str(exc)

    lookup: dict[tuple[Any, Any, Any], dict[str, Any]] = {}
    for chunk in chunks:
        key = (
            chunk.get("document_name"),
            chunk.get("page_number"),
            chunk.get("chunk_index"),
        )
        if key not in lookup:
            lookup[key] = chunk
    return lookup, len(chunks), None


def _load_questions_and_relevance(
    data_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, list[list[Any]]], str | None]:
    questions_path = data_dir / "benchmark_questions.json"
    if not questions_path.is_file():
        raise BenchmarkUnavailableError(
            f"Benchmark questions file not found: {questions_path.name}"
        )
    try:
        questions_doc = _load_json_file(questions_path)
    except (json.JSONDecodeError, OSError) as exc:
        logger.exception(
            "Could not read benchmark questions file %s",
            questions_path.name,
        )
        raise BenchmarkUnavailableError(
            "Benchmark questions file could not be read or contains invalid JSON."
        ) from exc

    if not isinstance(questions_doc, dict) or not isinstance(
        questions_doc.get("questions"), list
    ):
        raise BenchmarkUnavailableError(
            "Benchmark questions file has an invalid format."
        )
    questions = [
        item for item in questions_doc["questions"] if isinstance(item, dict)
    ]

    relevance_by_id: dict[str, list[list[Any]]] = {}
    relevance_warning: str | None = None
    relevance_path = data_dir / "benchmark_relevance.json"
    if not relevance_path.is_file():
        relevance_warning = f"Benchmark relevance file not found: {relevance_path.name}"
    else:
        try:
            relevance_doc = _load_json_file(relevance_path)
            if not isinstance(relevance_doc, list):
                raise ValueError("expected a list of relevance records.")
            for entry in relevance_doc:
                if not isinstance(entry, dict):
                    continue
                qid = entry.get("question_id")
                raw_chunks = entry.get("relevant_chunks", [])
                if not isinstance(qid, str) or not isinstance(raw_chunks, list):
                    continue
                identities: list[list[Any]] = []
                for rc in raw_chunks:
                    if isinstance(rc, dict):
                        identities.append([
                            rc.get("document_name"),
                            rc.get("page_number"),
                            rc.get("chunk_index"),
                        ])
                relevance_by_id[qid] = identities
        except (json.JSONDecodeError, OSError, ValueError):
            logger.exception(
                "Could not load benchmark relevance labels from %s",
                relevance_path.name,
            )
            relevance_warning = "Benchmark relevance labels could not be loaded."

    return questions, relevance_by_id, relevance_warning


def _benchmark_files_signature(root: Path) -> tuple[Any, ...]:
    names = [
        "benchmark_questions.json",
        "benchmark_relevance.json",
        "benchmark_chunks.jsonl",
        *(spec[0] for spec in BENCHMARK_REPORT_SPECS.values()),
    ]
    signature = []
    for name in names:
        path = root / name
        try:
            stat = path.stat()
            signature.append((name, stat.st_mtime_ns, stat.st_size))
        except OSError:
            signature.append((name, None, None))
    return tuple(signature)


def load_benchmark_reports(data_dir: str | Path = DATA_DIR) -> dict[str, Any]:
    """Load precomputed benchmark reports read-only with mtime-keyed caching."""

    root = Path(data_dir).resolve()
    signature = _benchmark_files_signature(root)
    with _BENCHMARK_REPORTS_CACHE_LOCK:
        cached = _BENCHMARK_REPORTS_CACHE.get(root)
        if cached is not None and cached[0] == signature:
            return cached[1]

    questions, relevance_by_id, relevance_warning = _load_questions_and_relevance(root)
    chunk_lookup, chunk_count, chunk_warning = _build_benchmark_chunk_lookup(root)

    warnings: list[str] = []
    if relevance_warning:
        warnings.append(relevance_warning)
    if chunk_warning:
        warnings.append(chunk_warning)

    reports: dict[str, dict[str, Any]] = {}
    cutoffs: list[int] = [1, 3, 5]
    seen_cutoffs = False

    for method in METHOD_ORDER:
        filename, _ = BENCHMARK_REPORT_SPECS[method]
        report_path = root / filename
        if not report_path.is_file():
            reports[method] = {
                "status": "missing",
                "error": f"Precomputed report not found: {filename}",
                "data": None,
            }
            continue
        try:
            data = _load_json_file(report_path)
            if not isinstance(data, dict):
                raise ValueError("Report root must be a JSON object.")
            if not isinstance(data.get("individual_results"), list):
                raise ValueError("Report is missing 'individual_results' list.")
            if not isinstance(data.get("macro_average"), dict):
                raise ValueError("Report is missing 'macro_average' object.")
        except (json.JSONDecodeError, OSError, ValueError):
            logger.exception("Invalid precomputed benchmark report %s", filename)
            reports[method] = {
                "status": "invalid",
                "error": f"Precomputed report '{filename}' is invalid or unreadable.",
                "data": None,
            }
            continue

        if not seen_cutoffs and isinstance(data.get("cutoffs"), list):
            cutoffs = list(data["cutoffs"])
            seen_cutoffs = True
        if chunk_count is None and _is_valid_int(data.get("corpus_chunk_count")):
            chunk_count = data["corpus_chunk_count"]

        reports[method] = {
            "status": "ok",
            "error": None,
            "data": data,
        }

    result = {
        "questions": questions,
        "relevance_by_id": relevance_by_id,
        "chunk_lookup": chunk_lookup,
        "chunk_count": chunk_count,
        "cutoffs": cutoffs,
        "reports": reports,
        "warnings": warnings,
    }
    with _BENCHMARK_REPORTS_CACHE_LOCK:
        _BENCHMARK_REPORTS_CACHE[root] = (signature, result)
    return result


def _null_secondary_scores() -> dict[str, float | None]:
    return {
        "rrf_score": None,
        "bm25_score": None,
        "semantic_score": None,
        "reranker_score": None,
    }


def _format_live_result_item(
    *,
    method: str,
    rank: int,
    score: float,
    chunk: Mapping[str, Any],
    retriever_ranks: Mapping[str, int] | None = None,
    secondary_scores: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    return {
        "rank": rank,
        "score": float(score),
        "score_type": SCORE_TYPES[method],
        "secondary_scores": secondary_scores or _null_secondary_scores(),
        "retriever_ranks": dict(retriever_ranks or {}),
        "identity_key": chunk_identity_key(chunk),
        "display_identity": _safe_display_identity(chunk),
        "chunk": normalize_chunk(chunk),
    }


def _empty_method_payload(
    *,
    method: str,
    status: str,
    available: bool,
    requested_top_k: int,
    error: str | None = None,
    latency_ms: float | None = None,
    total_latency_ms: float | None = None,
    duplicates_removed: int = 0,
) -> dict[str, Any]:
    return {
        "method": method,
        "label": METHOD_LABELS[method],
        "status": status,
        "available": available,
        "score_type": SCORE_TYPES[method],
        "score_description": SCORE_DESCRIPTIONS[method],
        "latency_ms": latency_ms,
        "total_latency_ms": total_latency_ms,
        "requested_top_k": requested_top_k,
        "returned_count": 0,
        "duplicates_removed": duplicates_removed,
        "error": error,
        "results": [],
    }


class RetrievalLabService:
    """Coordinate live/benchmark comparison and precomputed benchmark reports."""

    def __init__(
        self,
        *,
        live_retrieval_service: Any | None = None,
        live_retrieval_service_getter: Callable[[], Any] | None = None,
        live_vector_store_getter: Callable[[], Any] | None = None,
        live_lock: RLock | None = None,
        embedding_function: Callable[[list[str]], Any] | None = None,
        data_dir: str | Path = DATA_DIR,
        benchmark_chunk_loader: Callable[[Path], list[dict[str, Any]]] | None = None,
        reranker_getter: Callable[[], Any] | None = None,
        embedding_lock: RLock | None = None,
        reranker_lock: RLock | None = None,
        benchmark_embed_batch_size: int = DEFAULT_BENCHMARK_EMBED_BATCH_SIZE,
    ) -> None:
        self._live_retrieval_service = live_retrieval_service
        self._live_retrieval_service_getter = live_retrieval_service_getter
        self._live_vector_store_getter = live_vector_store_getter
        self._live_lock = live_lock or RLock()
        self._embedding_function = embedding_function
        self._data_dir = Path(data_dir)
        self._benchmark_chunk_loader = benchmark_chunk_loader or load_benchmark_chunks
        self._reranker_getter = reranker_getter
        self._benchmark_embed_batch_size = benchmark_embed_batch_size

        # Lock hierarchy (always acquire in this order to prevent deadlocks):
        # 1. Corpus lock (_live_lock + service.lock, OR _benchmark_lock)
        # 2. _embedding_lock (leaf lock around shared embedding ONNX/tokenizer)
        # 3. _reranker_lock (leaf lock around shared reranker ONNX/tokenizer)
        self._benchmark_lock = RLock()
        self._embedding_lock = embedding_lock or RLock()
        self._reranker_lock = reranker_lock or RLock()

        self._benchmark_state: dict[str, Any] | None = None

    def _get_live_retrieval_service(self) -> Any:
        if self._live_retrieval_service_getter is not None:
            return self._live_retrieval_service_getter()
        return self._live_retrieval_service

    def _get_live_vector_store(self) -> Any:
        if self._live_vector_store_getter is not None:
            return self._live_vector_store_getter()
        service = self._get_live_retrieval_service()
        return getattr(service, "vector_store", None) if service is not None else None

    def _get_embedding_function(self, live_service: Any | None) -> Callable[[list[str]], Any]:
        if self._embedding_function is not None:
            return self._embedding_function
        semantic_retriever = getattr(live_service, "semantic_retriever", None)
        embed_fn = getattr(semantic_retriever, "embedding_function", None)
        if not callable(embed_fn):
            raise RuntimeError("No embedding function is configured.")
        return embed_fn

    def _get_reranker(self, live_service: Any | None) -> Any:
        if self._reranker_getter is not None:
            return self._reranker_getter()
        return getattr(live_service, "reranker", None) if live_service is not None else None

    def _embed_texts(
        self,
        embed_fn: Callable[[list[str]], Any],
        texts: list[str],
    ) -> np.ndarray:
        """Run embedding inference under the shared embedding leaf lock."""

        with self._embedding_lock:
            raw = embed_fn(texts)
        matrix = np.asarray(raw, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(texts):
            raise RuntimeError("Embedding output shape does not match input count.")
        if matrix.shape[1] <= 0 or not np.isfinite(matrix).all():
            raise RuntimeError("Embedding output contains invalid or non-finite values.")
        return matrix

    def _ensure_benchmark_index(self) -> dict[str, Any]:
        """Lazily build and cache the isolated in-memory benchmark index."""

        with self._benchmark_lock:
            if self._benchmark_state is not None:
                return self._benchmark_state

            chunks_path = self._data_dir / "benchmark_chunks.jsonl"
            chunks = self._benchmark_chunk_loader(chunks_path)
            if not chunks:
                raise BenchmarkUnavailableError("Benchmark chunk dataset is empty.")

            live_service = self._get_live_retrieval_service()
            embed_fn = self._get_embedding_function(live_service)

            batch_size = max(1, int(self._benchmark_embed_batch_size))
            embedding_batches: list[np.ndarray] = []
            for start in range(0, len(chunks), batch_size):
                batch_texts = [chunk["text"] for chunk in chunks[start : start + batch_size]]
                embedding_batches.append(self._embed_texts(embed_fn, batch_texts))

            matrix = np.concatenate(embedding_batches, axis=0)
            embedding_batches.clear()
            del embedding_batches

            vector_store = VectorStore(dimension=int(matrix.shape[1]))
            vector_store.add_chunks(chunks, matrix)
            del matrix

            # Build isolated BM25 & HybridService wrapper that never touches live state.
            keyword_retriever = BM25Search(vector_store.chunks)
            service = RetrievalService(vector_store, embed_fn, reranker=None)
            service.keyword_retriever = keyword_retriever
            service.hybrid_retriever = HybridSearch(
                service.semantic_retriever,
                keyword_retriever,
            )

            gc.collect()

            self._benchmark_state = {
                "vector_store": vector_store,
                "retrieval_service": service,
                "chunk_count": len(chunks),
            }
            return self._benchmark_state

    def get_status(self) -> dict[str, Any]:
        """Return readiness status without triggering benchmark embedding generation."""

        live_service = self._get_live_retrieval_service()
        live_store = self._get_live_vector_store()
        live_chunks = getattr(live_store, "chunks", []) if live_store is not None else []
        live_count = len(live_chunks)

        reranker = self._get_reranker(live_service)
        reranker_available, reranker_status, reranker_reason = _check_reranker_status(reranker)

        chunks_path = self._data_dir / "benchmark_chunks.jsonl"
        benchmark_chunk_count: int | None = None
        benchmark_available = chunks_path.is_file()
        if self._benchmark_state is not None:
            benchmark_chunk_count = self._benchmark_state["chunk_count"]
        elif benchmark_available:
            try:
                with chunks_path.open("r", encoding="utf-8") as source:
                    benchmark_chunk_count = sum(1 for line in source if line.strip())
            except OSError:
                benchmark_available = False

        reports_available = {
            method: (self._data_dir / spec[0]).is_file()
            for method, spec in BENCHMARK_REPORT_SPECS.items()
        }

        return {
            "live": {
                "ready": live_count > 0,
                "chunk_count": live_count,
            },
            "benchmark": {
                "available": benchmark_available,
                "chunk_count": benchmark_chunk_count,
                "index_loaded": self._benchmark_state is not None,
                "reports_available": reports_available,
            },
            "reranker": {
                "available": reranker_available,
                "status": reranker_status,
                "reason": reranker_reason,
                "model_dir_name": _extract_model_dir_name(reranker),
            },
        }

    def compare(
        self,
        query: str,
        *,
        corpus: str = "live",
        top_k: int = DEFAULT_TOP_K,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        reranker_batch_size: int = DEFAULT_RERANKER_BATCH_SIZE,
    ) -> dict[str, Any]:
        """Run BM25, Semantic, Hybrid RRF, and Cross-Encoder on one consistent snapshot."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")
        if corpus not in ("live", "benchmark"):
            raise ValueError("corpus must be 'live' or 'benchmark'.")
        if not _is_valid_int(top_k) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if not _is_valid_int(candidate_k) or candidate_k <= 0:
            raise ValueError("candidate_k must be a positive integer.")
        if candidate_k < top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k.")
        if not _is_valid_int(reranker_batch_size) or reranker_batch_size <= 0:
            raise ValueError("reranker_batch_size must be a positive integer.")

        live_service = self._get_live_retrieval_service()
        embed_fn = self._get_embedding_function(live_service)
        reranker = self._get_reranker(live_service)

        if corpus == "live":
            if live_service is None:
                raise CorpusEmptyError("Upload a PDF before searching.")
            with self._live_lock:
                inner_lock = getattr(live_service, "lock", None)
                if inner_lock is not None:
                    with inner_lock:
                        return self._execute_comparison(
                            query=query,
                            corpus=corpus,
                            service=live_service,
                            vector_store=self._get_live_vector_store(),
                            embed_fn=embed_fn,
                            reranker=reranker,
                            top_k=top_k,
                            candidate_k=candidate_k,
                            reranker_batch_size=reranker_batch_size,
                        )
                return self._execute_comparison(
                    query=query,
                    corpus=corpus,
                    service=live_service,
                    vector_store=self._get_live_vector_store(),
                    embed_fn=embed_fn,
                    reranker=reranker,
                    top_k=top_k,
                    candidate_k=candidate_k,
                    reranker_batch_size=reranker_batch_size,
                )

        # Benchmark mode: acquire isolated benchmark lock (never live_lock).
        benchmark_state = self._ensure_benchmark_index()
        with self._benchmark_lock:
            return self._execute_comparison(
                query=query,
                corpus=corpus,
                service=benchmark_state["retrieval_service"],
                vector_store=benchmark_state["vector_store"],
                embed_fn=embed_fn,
                reranker=reranker,
                top_k=top_k,
                candidate_k=candidate_k,
                reranker_batch_size=reranker_batch_size,
            )

    def _execute_comparison(
        self,
        *,
        query: str,
        corpus: str,
        service: Any,
        vector_store: Any,
        embed_fn: Callable[[list[str]], Any],
        reranker: Any,
        top_k: int,
        candidate_k: int,
        reranker_batch_size: int,
    ) -> dict[str, Any]:
        chunks = list(getattr(vector_store, "chunks", [])) if vector_store is not None else []
        if not chunks:
            raise CorpusEmptyError("Upload a PDF before searching.")

        corpus_chunk_count = len(chunks)
        dup_corpus_count, has_dup_display = detect_duplicate_corpus_identities(chunks)

        keyword_retriever = service.keyword_retriever
        hybrid_retriever = getattr(service, "hybrid_retriever", None)
        rrf_k = getattr(hybrid_retriever, "rrf_k", DEFAULT_RRF_K)

        # 1. Embed query once under the shared embedding leaf lock.
        t0 = time.perf_counter()
        query_embedding = self._embed_texts(embed_fn, [query])[0]
        query_embedding_ms = _round_ms(time.perf_counter() - t0)

        # 2. BM25 search up to candidate_k.
        t0 = time.perf_counter()
        raw_bm25 = keyword_retriever.search(query, top_k=candidate_k)
        bm25_search_ms = _round_ms(time.perf_counter() - t0)
        bm25_unique, bm25_dups = deduplicate_results(raw_bm25)
        bm25_display = bm25_unique[:top_k]

        # 3. Semantic search up to candidate_k using the shared query embedding.
        t0 = time.perf_counter()
        raw_semantic = vector_store.search(query_embedding, top_k=candidate_k)
        semantic_search_ms = _round_ms(time.perf_counter() - t0)
        semantic_unique, semantic_dups = deduplicate_results(raw_semantic)
        semantic_display = semantic_unique[:top_k]

        # 4. RRF fusion over the exact semantic and BM25 candidate pools.
        t0 = time.perf_counter()
        unique_candidates, raw_fused_count, fusion_dups = fuse_candidates(
            semantic_unique,
            bm25_unique,
            rrf_k=rrf_k,
        )
        rrf_fusion_ms = _round_ms(time.perf_counter() - t0)
        hybrid_display = unique_candidates[:top_k]

        semantic_total_ms = round(query_embedding_ms + semantic_search_ms, 3)
        hybrid_total_ms = round(
            query_embedding_ms + bm25_search_ms + semantic_search_ms + rrf_fusion_ms,
            3,
        )

        # Build standalone and hybrid payloads.
        bm25_items = [
            _format_live_result_item(
                method="bm25",
                rank=rank,
                score=item["score"],
                chunk=item["chunk"],
                retriever_ranks={"keyword": rank},
                secondary_scores={
                    **_null_secondary_scores(),
                    "bm25_score": float(item["score"]),
                },
            )
            for rank, item in enumerate(bm25_display, start=1)
        ]
        bm25_payload = {
            "method": "bm25",
            "label": METHOD_LABELS["bm25"],
            "status": "ok",
            "available": True,
            "score_type": SCORE_TYPES["bm25"],
            "score_description": SCORE_DESCRIPTIONS["bm25"],
            "latency_ms": bm25_search_ms,
            "total_latency_ms": bm25_search_ms,
            "requested_top_k": top_k,
            "returned_count": len(bm25_items),
            "duplicates_removed": bm25_dups,
            "error": None,
            "results": bm25_items,
        }

        semantic_items = [
            _format_live_result_item(
                method="semantic",
                rank=rank,
                score=item["score"],
                chunk=item["chunk"],
                retriever_ranks={"semantic": rank},
                secondary_scores={
                    **_null_secondary_scores(),
                    "semantic_score": float(item["score"]),
                },
            )
            for rank, item in enumerate(semantic_display, start=1)
        ]
        semantic_payload = {
            "method": "semantic",
            "label": METHOD_LABELS["semantic"],
            "status": "ok",
            "available": True,
            "score_type": SCORE_TYPES["semantic"],
            "score_description": SCORE_DESCRIPTIONS["semantic"],
            "latency_ms": semantic_total_ms,
            "total_latency_ms": semantic_total_ms,
            "requested_top_k": top_k,
            "returned_count": len(semantic_items),
            "duplicates_removed": semantic_dups,
            "error": None,
            "results": semantic_items,
        }

        hybrid_items = [
            _format_live_result_item(
                method="hybrid_rrf",
                rank=rank,
                score=item["score"],
                chunk=item["chunk"],
                retriever_ranks=item.get("retriever_ranks", {}),
                secondary_scores={
                    "rrf_score": float(item["score"]),
                    "bm25_score": item.get("bm25_score"),
                    "semantic_score": item.get("semantic_score"),
                    "reranker_score": None,
                },
            )
            for rank, item in enumerate(hybrid_display, start=1)
        ]
        hybrid_payload = {
            "method": "hybrid_rrf",
            "label": METHOD_LABELS["hybrid_rrf"],
            "status": "ok",
            "available": True,
            "score_type": SCORE_TYPES["hybrid_rrf"],
            "score_description": SCORE_DESCRIPTIONS["hybrid_rrf"],
            "latency_ms": rrf_fusion_ms,
            "total_latency_ms": hybrid_total_ms,
            "requested_top_k": top_k,
            "returned_count": len(hybrid_items),
            "duplicates_removed": fusion_dups,
            "error": None,
            "results": hybrid_items,
        }

        # 5. Cross-encoder reranking over the FULL unique_candidates pool.
        #    Never substitute hybrid_rrf results if unavailable or failing.
        reranker_available, reranker_status, reranker_reason = _check_reranker_status(reranker)
        rerank_ms: float | None = None
        cross_encoder_input_count = 0

        if not reranker_available:
            reranked_payload = _empty_method_payload(
                method="reranked",
                status="unavailable",
                available=False,
                requested_top_k=top_k,
                error=reranker_reason,
            )
        elif not unique_candidates:
            reranked_payload = _empty_method_payload(
                method="reranked",
                status="empty_pool",
                available=True,
                requested_top_k=top_k,
                latency_ms=0.0,
                total_latency_ms=hybrid_total_ms,
            )
        else:
            cross_encoder_input_count = len(unique_candidates)
            reranker_inputs = [
                {
                    "score": candidate["score"],
                    "chunk": candidate["chunk"],
                    "retriever_ranks": candidate.get("retriever_ranks", {}),
                    "bm25_score": candidate.get("bm25_score"),
                    "semantic_score": candidate.get("semantic_score"),
                }
                for candidate in unique_candidates
            ]
            # Map candidate keys to fusion metadata in case reranker drops extra fields.
            candidate_meta = {
                chunk_identity_tuple(candidate["chunk"]): candidate
                for candidate in unique_candidates
            }
            try:
                t0 = time.perf_counter()
                with self._reranker_lock:
                    raw_reranked = reranker.rerank(
                        query,
                        reranker_inputs,
                        top_k=top_k,
                        batch_size=reranker_batch_size,
                    )
                rerank_ms = _round_ms(time.perf_counter() - t0)
                validated_reranked = _validate_reranked_output(
                    raw_reranked,
                    unique_candidates,
                    top_k,
                )
            except Exception:
                logger.exception("Retrieval Lab reranker execution failed")
                rerank_ms = None
                reranker_status = "error"
                reranker_reason = "Cross-encoder reranker execution failed."
                reranked_payload = _empty_method_payload(
                    method="reranked",
                    status="error",
                    available=True,
                    requested_top_k=top_k,
                    error=reranker_reason,
                )
            else:
                reranked_items = []
                for rank, item in enumerate(validated_reranked, start=1):
                    meta = candidate_meta[chunk_identity_tuple(item["chunk"])]
                    reranker_score = float(item["reranker_score"])
                    reranked_items.append(
                        _format_live_result_item(
                            method="reranked",
                            rank=rank,
                            score=reranker_score,
                            chunk=item["chunk"],
                            retriever_ranks=item.get(
                                "retriever_ranks",
                                meta.get("retriever_ranks", {}),
                            ),
                            secondary_scores={
                                "rrf_score": float(meta["score"]),
                                "bm25_score": meta.get("bm25_score"),
                                "semantic_score": meta.get("semantic_score"),
                                "reranker_score": reranker_score,
                            },
                        )
                    )
                reranked_total_ms = round(hybrid_total_ms + rerank_ms, 3)
                reranked_payload = {
                    "method": "reranked",
                    "label": METHOD_LABELS["reranked"],
                    "status": "ok",
                    "available": True,
                    "score_type": SCORE_TYPES["reranked"],
                    "score_description": SCORE_DESCRIPTIONS["reranked"],
                    "latency_ms": rerank_ms,
                    "total_latency_ms": reranked_total_ms,
                    "requested_top_k": top_k,
                    "returned_count": len(reranked_items),
                    "duplicates_removed": 0,
                    "error": None,
                    "results": reranked_items,
                }

        bm25_shortfall = max(0, top_k - len(bm25_items))
        warnings: list[str] = []
        if has_dup_display:
            warnings.append(
                "Corpus contains duplicate (document_name, page_number, chunk_index) entries across document_id values."
            )
        if bm25_shortfall > 0:
            warnings.append(
                f"BM25 returned {len(bm25_items)} of {top_k} requested results."
            )
        if reranker_status == "unavailable":
            warnings.append(
                "Cross-encoder reranker is unavailable; 'reranked' results were omitted instead of falling back to Hybrid RRF."
            )
        elif reranker_status == "error":
            warnings.append(
                "Cross-encoder reranker execution failed; 'reranked' results were omitted instead of falling back to Hybrid RRF."
            )

        total_ms = round(hybrid_total_ms + (rerank_ms or 0.0), 3)

        return {
            "query": query,
            "corpus": corpus,
            "top_k": top_k,
            "candidate_k": candidate_k,
            "rrf_k": rrf_k,
            "corpus_chunk_count": corpus_chunk_count,
            "reranker": {
                "available": reranker_available,
                "status": reranker_status,
                "error": reranker_reason,
            },
            "candidate_pool": {
                "semantic_candidates": len(semantic_unique),
                "bm25_candidates": len(bm25_unique),
                "fused_candidates": raw_fused_count,
                "unique_fused_candidates": len(unique_candidates),
                "duplicates_removed": fusion_dups,
                "cross_encoder_input_count": cross_encoder_input_count,
            },
            "timings_ms": {
                "query_embedding_ms": query_embedding_ms,
                "bm25_search_ms": bm25_search_ms,
                "semantic_search_ms": semantic_search_ms,
                "rrf_fusion_ms": rrf_fusion_ms,
                "rerank_ms": rerank_ms,
                "total_ms": total_ms,
            },
            "diagnostics": {
                "bm25_shortfall": bm25_shortfall,
                "duplicate_identities_in_corpus": dup_corpus_count,
                "corpus_has_duplicate_display_identities": has_dup_display,
                "warnings": warnings,
            },
            "methods": {
                "bm25": bm25_payload,
                "semantic": semantic_payload,
                "hybrid_rrf": hybrid_payload,
                "reranked": reranked_payload,
            },
        }

    def get_benchmark_summary(self) -> dict[str, Any]:
        """Return aggregated precomputed benchmark metrics across all methods."""

        loaded = load_benchmark_reports(self._data_dir)
        questions = loaded["questions"]
        relevance_by_id = loaded["relevance_by_id"]
        reports = loaded["reports"]

        available_methods = [m for m in METHOD_ORDER if reports[m]["status"] == "ok"]
        missing_methods = [m for m in METHOD_ORDER if reports[m]["status"] != "ok"]

        methods_summary: dict[str, Any] = {}
        for method in METHOD_ORDER:
            entry = reports[method]
            if entry["status"] != "ok":
                methods_summary[method] = {
                    "method": method,
                    "label": METHOD_LABELS[method],
                    "status": entry["status"],
                    "score_type": SCORE_TYPES[method],
                    "score_description": SCORE_DESCRIPTIONS[method],
                    "macro_average": None,
                    "metadata": {},
                    "error": entry["error"],
                }
                continue
            data = entry["data"]
            methods_summary[method] = {
                "method": method,
                "label": METHOD_LABELS[method],
                "status": "ok",
                "score_type": SCORE_TYPES[method],
                "score_description": SCORE_DESCRIPTIONS[method],
                "macro_average": data["macro_average"],
                "metadata": _safe_report_metadata(data),
                "error": None,
            }

        question_summaries = []
        for q in questions:
            qid = q.get("question_id")
            question_summaries.append({
                "question_id": qid,
                "question": q.get("question"),
                "source_document": q.get("source_document"),
                "supporting_page_numbers": q.get("supporting_page_numbers", []),
                "relevant_chunk_count": len(relevance_by_id.get(qid, [])),
            })

        return {
            "available_methods": available_methods,
            "missing_methods": missing_methods,
            "cutoffs": loaded["cutoffs"],
            "question_count": len(questions),
            "corpus_chunk_count": loaded["chunk_count"],
            "warnings": loaded["warnings"],
            "methods": methods_summary,
            "questions": question_summaries,
        }

    def get_benchmark_question_comparison(self, question_id: str) -> dict[str, Any]:
        """Return precomputed per-question comparison with hydrated hybrid chunks."""

        loaded = load_benchmark_reports(self._data_dir)
        questions = loaded["questions"]
        question = next(
            (q for q in questions if q.get("question_id") == question_id),
            None,
        )
        if question is None:
            raise BenchmarkQuestionNotFoundError("Benchmark question not found.")

        relevant_identities = loaded["relevance_by_id"].get(question_id, [])
        relevant_set = {tuple(item) for item in relevant_identities}
        chunk_lookup = loaded["chunk_lookup"]
        reports = loaded["reports"]

        methods_detail: dict[str, Any] = {}
        for method in METHOD_ORDER:
            entry = reports[method]
            _, results_key = BENCHMARK_REPORT_SPECS[method]
            if entry["status"] != "ok":
                methods_detail[method] = {
                    "method": method,
                    "label": METHOD_LABELS[method],
                    "status": entry["status"],
                    "score_type": SCORE_TYPES[method],
                    "score_description": SCORE_DESCRIPTIONS[method],
                    "metrics": None,
                    "retrieved_chunks": [],
                    "results": [],
                    "error": entry["error"],
                }
                continue

            q_record = next(
                (
                    item
                    for item in entry["data"]["individual_results"]
                    if isinstance(item, dict) and item.get("question_id") == question_id
                ),
                None,
            )
            if q_record is None:
                methods_detail[method] = {
                    "method": method,
                    "label": METHOD_LABELS[method],
                    "status": "missing",
                    "score_type": SCORE_TYPES[method],
                    "score_description": SCORE_DESCRIPTIONS[method],
                    "metrics": None,
                    "retrieved_chunks": [],
                    "results": [],
                    "error": f"Question {question_id} missing from {method} report.",
                }
                continue

            raw_results = q_record.get(results_key, [])
            normalized_results = []
            for fallback_rank, item in enumerate(raw_results, start=1):
                if not isinstance(item, Mapping):
                    continue
                raw_chunk = item.get("chunk")
                identity = item.get("identity")
                if not isinstance(identity, list) and isinstance(raw_chunk, Mapping):
                    identity = _safe_display_identity(raw_chunk)
                elif not isinstance(identity, list):
                    identity = [None, None, None]

                if raw_chunk is None and len(identity) == 3:
                    raw_chunk = chunk_lookup.get(tuple(identity))

                normalized_chunk = normalize_chunk(raw_chunk)
                if method == "reranked":
                    primary_score = item.get("reranker_score")
                    secondary = {
                        "rrf_score": item.get("score"),
                        "bm25_score": None,
                        "semantic_score": None,
                        "reranker_score": primary_score,
                    }
                elif method == "hybrid_rrf":
                    primary_score = item.get("score")
                    secondary = {
                        "rrf_score": primary_score,
                        "bm25_score": None,
                        "semantic_score": None,
                        "reranker_score": None,
                    }
                elif method == "bm25":
                    primary_score = item.get("score")
                    secondary = {
                        **_null_secondary_scores(),
                        "bm25_score": primary_score,
                    }
                else:
                    primary_score = item.get("score")
                    secondary = {
                        **_null_secondary_scores(),
                        "semantic_score": primary_score,
                    }

                is_relevant = tuple(identity) in relevant_set
                normalized_results.append({
                    "rank": item.get("rank", fallback_rank),
                    "score": primary_score,
                    "score_type": SCORE_TYPES[method],
                    "secondary_scores": secondary,
                    "retriever_ranks": dict(item.get("retriever_ranks") or {}),
                    "identity": identity,
                    "chunk": normalized_chunk,
                    "is_relevant": is_relevant,
                })

            methods_detail[method] = {
                "method": method,
                "label": METHOD_LABELS[method],
                "status": "ok",
                "score_type": SCORE_TYPES[method],
                "score_description": SCORE_DESCRIPTIONS[method],
                "metrics": q_record.get("metrics"),
                "retrieved_chunks": q_record.get("retrieved_chunks", []),
                "results": normalized_results,
                "error": None,
            }

        return {
            "question_id": question_id,
            "question": question.get("question"),
            "source_document": question.get("source_document"),
            "reference_answer": question.get("reference_answer"),
            "supporting_page_numbers": question.get("supporting_page_numbers", []),
            "relevance_explanation": question.get("relevance_explanation"),
            "relevant_chunks": relevant_identities,
            "cutoffs": loaded["cutoffs"],
            "warnings": loaded["warnings"],
            "methods": methods_detail,
        }
