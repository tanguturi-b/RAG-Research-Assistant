
import math
import re
from collections import Counter


STOP_WORDS = {
    "what", "are", "is", "the", "in", "of",
    "a", "an", "and", "to", "for", "on",
    "how", "does", "do", "covered",
    "my", "doubt", "explain", "about", "please",
    "can", "you", "tell", "me", "give",
}

def tokenize(text):
    words = re.findall(r"\b\w+\b", text.casefold())

    normalized_words = []

    for word in words:
        if word == "i":
            word = "1"
        elif word == "ii":
            word = "2"
        elif word == "iii":
            word = "3"
        elif word == "iv":
            word = "4"
        elif word == "v":
            word = "5"

        if word not in STOP_WORDS:
            normalized_words.append(word)

    return normalized_words
class BM25Search:

    def __init__(self, chunks, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.chunks = chunks

        self.tokenized_chunks = [
            tokenize(chunk["text"])
            for chunk in chunks
        ]

        self.document_lengths = [
            len(tokens)
            for tokens in self.tokenized_chunks
        ]

        self.total_documents = len(chunks)

        self.average_length = (
            sum(self.document_lengths) / self.total_documents
            if self.total_documents else 0
        )

        self.document_frequencies = Counter()

        for tokens in self.tokenized_chunks:
            self.document_frequencies.update(set(tokens))

        self.idf = {}

        for term, frequency in self.document_frequencies.items():
            self.idf[term] = math.log(
                1 + (
                    self.total_documents - frequency + 0.5
                ) / (frequency + 0.5)
            )

    def search(self, query, top_k=5, allowed_document_ids=None):
        """Return chunks ranked by BM25 relevance."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_terms = tokenize(query)

        if not query_terms or not self.chunks:
            return []

        allowed = set(allowed_document_ids) if allowed_document_ids is not None else None
        scores = []

        for index, tokens in enumerate(self.tokenized_chunks):
            if allowed is not None and self.chunks[index].get("document_id") not in allowed:
                continue

            term_counts = Counter(tokens)
            document_length = self.document_lengths[index]

            score = 0.0

            for term in query_terms:

                if term not in self.idf:
                    continue

                frequency = term_counts[term]

                if frequency == 0:
                    continue

                length_factor = (
                    self.k1 * (
                        1 - self.b
                        + self.b * document_length / self.average_length
                    )
                ) if self.average_length else 0

                numerator = frequency * (self.k1 + 1)

                denominator = frequency + length_factor

                score += self.idf[term] * (
                    numerator / denominator
                )

            if score > 0:
                scores.append({
                    "score": score,
                    "chunk": self.chunks[index]
                })

        scores.sort(
            key=lambda result: result["score"],
            reverse=True
        )

        return scores[:top_k]
