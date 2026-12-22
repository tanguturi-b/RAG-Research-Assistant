
from backend.bm25_search import BM25Search
from backend.hybrid_search import HybridSearch


class SemanticRetriever:
    """Adapt text questions to the existing FAISS interface."""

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

    def __init__(self, vector_store, embedding_function):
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

    def refresh(self):
        """Rebuild BM25 using all currently indexed chunks."""

        self.keyword_retriever = BM25Search(
            self.vector_store.chunks
        )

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
            candidate_k = max(top_k * 3, 20)

        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero.")

        return self.hybrid_retriever.search(
            query,
            top_k=top_k,
            candidate_k=candidate_k
        )
