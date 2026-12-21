
import faiss
import numpy as np


class VectorStore:

    def __init__(self, dimension=384):
        self.dimension = dimension

        # Create a FAISS index using cosine similarity
        self.index = faiss.IndexFlatIP(dimension)

        # Keep the original chunk information
        self.chunks = []

    def add_chunks(self, chunks, embeddings):

        embeddings = np.asarray(
            embeddings, dtype=np.float32
        )

        if embeddings.ndim != 2 or embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimensions are incorrect.")

        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embedding counts must match.")

        # Add vectors to FAISS
        self.index.add(embeddings)

        # Preserve chunk metadata
        self.chunks.extend(chunks)

    def search(self, query_embedding, top_k=5):

        if self.index.ntotal == 0:
            return []

        query_embedding = np.asarray(
            query_embedding, dtype=np.float32
        ).reshape(1, -1)

        if query_embedding.shape[1] != self.dimension:
            raise ValueError("Query embedding dimension is incorrect.")

        scores, indices = self.index.search(
            query_embedding,
            min(top_k, self.index.ntotal)
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            results.append({
                "score": float(score),
                "chunk": self.chunks[index]
            })

        return results
