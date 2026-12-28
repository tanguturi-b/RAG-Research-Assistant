
import math
from numbers import Real
from threading import RLock


from backend.bm25_search import BM25Search
from backend.config import DEFAULT_CANDIDATE_K, RERANKER_BATCH_SIZE
from backend.hybrid_search import HybridSearch


class SemanticRetriever:
    """Adapt text questions to the vector-store interface."""

    def __init__(self, vector_store, embedding_function):
        self.vector_store = vector_store
        self.embedding_function = embedding_function

    def search(self, query, top_k=5):
        query_embedding = self.embedding_function([query])[0]

        return self.vector_store.search(
            query_embedding,
            top_k=top_k
        )


class RetrievalService:
    """Coordinate semantic, keyword, and hybrid retrieval."""

    def __init__(self, vector_store, embedding_function, reranker=None):
        self.lock = RLock()
        self.vector_store = vector_store
        self.semantic_retriever = SemanticRetriever(
            vector_store,
            embedding_function
        )

        self.keyword_retriever = BM25Search([])

        self.hybrid_retriever = HybridSearch(
            self.semantic_retriever,
            self.keyword_retriever
        )
        self.reranker = reranker

    def refresh(self):
        """Rebuild BM25 using all currently indexed chunks."""
        with self.lock:
            store_lock = getattr(self.vector_store, "lock", None)
            if store_lock is None:
                chunks = list(self.vector_store.chunks)
            else:
                with store_lock:
                    chunks = list(self.vector_store.chunks)
            self.keyword_retriever = BM25Search(chunks)
            self.hybrid_retriever = HybridSearch(
                self.semantic_retriever,
                self.keyword_retriever
            )

    def search(self, query, top_k=5, candidate_k=None):
        """Run hybrid retrieval and return fused results."""

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if candidate_k is None:
            candidate_k = max(top_k * 3, DEFAULT_CANDIDATE_K)

        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero.")

        with self.lock:
            return self.hybrid_retriever.search(
                query,
                top_k=top_k,
                candidate_k=candidate_k
            )

    def reranked_search(
        self,
        query,
        top_k=5,
        candidate_k=None,
        reranker_batch_size=RERANKER_BATCH_SIZE,
    ):
        """Fuse candidates, rerank the full pool, and return the top reranked results."""

        if not isinstance(query, str):
            raise TypeError("Query must be a string.")
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if candidate_k is None:
            candidate_k = max(top_k * 3, DEFAULT_CANDIDATE_K)
        if isinstance(candidate_k, bool) or not isinstance(candidate_k, int):
            raise TypeError("candidate_k must be an integer.")
        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero.")
        if isinstance(reranker_batch_size, bool) or not isinstance(reranker_batch_size, int):
            raise TypeError("reranker_batch_size must be an integer.")
        if reranker_batch_size <= 0:
            raise ValueError("reranker_batch_size must be greater than zero.")
        if self.reranker is None:
            raise ValueError("A reranker dependency is required for reranked_search.")
        if not callable(getattr(self.reranker, "rerank", None)):
            raise ValueError("The configured reranker must provide a callable rerank method.")

        with self.lock:
            candidates = self.hybrid_retriever.get_fused_candidates(
                query,
                candidate_k,
            )

        unique_candidates = []
        seen = set()
        for candidate in candidates:
            chunk = candidate.get("chunk")
            if not isinstance(chunk, dict):
                raise ValueError("Fused candidate is missing a valid chunk.")
            key = self.hybrid_retriever._chunk_key(chunk)
            if key in seen:
                continue
            seen.add(key)
            unique_candidates.append(candidate)

        if not unique_candidates:
            return []

        try:
            reranked_results = self.reranker.rerank(
                query,
                unique_candidates,
                top_k=top_k,
                batch_size=reranker_batch_size,
            )
        except Exception as exc:
            raise RuntimeError(f"Reranker failed: {exc}") from exc

        if not isinstance(reranked_results, list):
            raise RuntimeError("Reranker failed: reranker output must be a list.")

        validated_results = []
        valid_candidate_keys = {
            self.hybrid_retriever._chunk_key(candidate["chunk"])
            for candidate in unique_candidates
        }
        returned_keys = set()
        for index, result in enumerate(reranked_results):
            if not isinstance(result, dict):
                raise RuntimeError(
                    f"Reranker failed: result {index} must be a dictionary."
                )
            chunk = result.get("chunk")
            if not isinstance(chunk, dict):
                raise RuntimeError(
                    f"Reranker failed: result {index} has no usable chunk."
                )
            if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
                raise RuntimeError(
                    f"Reranker failed: result {index} has no usable chunk text."
                )
            result_key = self.hybrid_retriever._chunk_key(chunk)
            if result_key not in valid_candidate_keys:
                raise RuntimeError(
                    f"Reranker failed: result {index} contains an unknown chunk."
                )
            if result_key in returned_keys:
                raise RuntimeError(
                    f"Reranker failed: result {index} duplicates a chunk."
                )
            returned_keys.add(result_key)
            score = result.get("reranker_score")
            if (
                isinstance(score, bool)
                or not isinstance(score, Real)
                or not math.isfinite(float(score))
            ):
                raise RuntimeError(
                    f"Reranker failed: result {index} has invalid reranker_score."
                )
            validated_results.append(result)

        expected_count = min(top_k, len(unique_candidates))
        if len(validated_results) < expected_count:
            raise RuntimeError(
                "Reranker failed: reranker output count is smaller than "
                f"{expected_count}."
            )
        return validated_results[:expected_count]
