import numpy as np
from threading import RLock


class VectorStore:

    def __init__(self, dimension=384):
        self.dimension = dimension
        self.chunks = []
        self.embeddings = np.empty((0, dimension), dtype=np.float32)
        self.lock = RLock()

    def add_chunks(self, chunks, embeddings):
        with self.lock:
            embeddings = np.asarray(embeddings, dtype=np.float32)

            if embeddings.ndim != 2 or embeddings.shape[1] != self.dimension:
                raise ValueError("Embedding dimensions are incorrect.")

            if len(chunks) != len(embeddings):
                raise ValueError("Chunk and embedding counts must match.")

            if len(embeddings) == 0:
                return

            if len(self.embeddings) == 0:
                self.embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
            else:
                self.embeddings = np.vstack((self.embeddings, embeddings))
            self.chunks.extend(chunks)

    def search(self, query_embedding, top_k=5, allowed_document_ids=None):
        with self.lock:
            if top_k <= 0:
                raise ValueError("top_k must be greater than zero.")

            if len(self.chunks) == 0:
                return []

            query_embedding = np.asarray(
                query_embedding, dtype=np.float32
            ).reshape(-1)

            if query_embedding.shape[0] != self.dimension:
                raise ValueError("Query embedding dimension is incorrect.")

            if allowed_document_ids is not None:
                allowed = set(allowed_document_ids)
                candidate_indices = np.array(
                    [
                        idx
                        for idx, chunk in enumerate(self.chunks)
                        if chunk.get("document_id") in allowed
                    ],
                    dtype=np.int64,
                )
                if candidate_indices.size == 0:
                    return []
                scores = self.embeddings[candidate_indices] @ query_embedding
                ranked_local = np.lexsort((candidate_indices, -scores))[
                    : min(top_k, candidate_indices.size)
                ]
                return [
                    {
                        "score": float(scores[int(local_idx)]),
                        "chunk": self.chunks[int(candidate_indices[int(local_idx)])],
                    }
                    for local_idx in ranked_local
                ]

            scores = self.embeddings @ query_embedding
            indices = np.arange(len(self.chunks))
            ranked_indices = np.lexsort((indices, -scores))[: min(top_k, len(self.chunks))]

            results = []
            for index in ranked_indices:
                results.append({
                    "score": float(scores[index]),
                    "chunk": self.chunks[int(index)]
                })

            return results

    def is_empty(self) -> bool:
        with self.lock:
            return not self.chunks
