
class HybridSearch:
    """Combine independent retrievers using Reciprocal Rank Fusion."""

    def __init__(
        self,
        semantic_retriever,
        keyword_retriever,
        rrf_k=60
    ):
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than zero.")

        self.semantic_retriever = semantic_retriever
        self.keyword_retriever = keyword_retriever
        self.rrf_k = rrf_k

    @staticmethod
    def _chunk_key(chunk):
        """Create a stable identity for a retrieved chunk."""

        return (
            chunk.get("document_id"),
            chunk.get("document_name"),
            chunk.get("page_number"),
            chunk.get("chunk_index"),
            chunk.get("text", "")
        )

    def get_fused_candidates(self, query, candidate_k, allowed_document_ids=None):
        """Retrieve and fuse the full candidate pool."""

        if allowed_document_ids is not None:
            semantic_results = self.semantic_retriever.search(
                query,
                top_k=candidate_k,
                allowed_document_ids=allowed_document_ids,
            )
            keyword_results = self.keyword_retriever.search(
                query,
                top_k=candidate_k,
                allowed_document_ids=allowed_document_ids,
            )
        else:
            semantic_results = self.semantic_retriever.search(
                query,
                top_k=candidate_k
            )

            keyword_results = self.keyword_retriever.search(
                query,
                top_k=candidate_k
            )

        fused = {}

        retrievers = {
            "semantic": semantic_results,
            "keyword": keyword_results
        }

        for retriever_name, results in retrievers.items():

            seen_in_retriever = set()

            for rank, result in enumerate(results, start=1):

                chunk = result["chunk"]
                key = self._chunk_key(chunk)

                # Do not count the same chunk twice
                # within a single retriever.
                if key in seen_in_retriever:
                    continue

                seen_in_retriever.add(key)

                if key not in fused:
                    fused[key] = {
                        "score": 0.0,
                        "chunk": chunk,
                        "retriever_ranks": {}
                    }

                fused[key]["score"] += (
                    1.0 / (self.rrf_k + rank)
                )

                fused[key]["retriever_ranks"][
                    retriever_name
                ] = rank

        return sorted(
            fused.values(),
            key=lambda item: item["score"],
            reverse=True
        )

    def search(self, query, top_k=5, candidate_k=None, allowed_document_ids=None):
        """Retrieve from both engines and fuse their rankings."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if candidate_k is None:
            candidate_k = top_k

        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero.")

        ranked_results = self.get_fused_candidates(
            query,
            candidate_k,
            allowed_document_ids=allowed_document_ids,
        )
        return ranked_results[:top_k]
