
from backend.embeddings import generate_embeddings
from backend.vector_store import VectorStore

chunks = [
    {
        "document_name": "paper1.pdf",
        "page_number": 1,
        "chunk_index": 0,
        "text": "Machine learning helps computers learn patterns from data."
    },
    {
        "document_name": "paper2.pdf",
        "page_number": 3,
        "chunk_index": 1,
        "text": "Deep learning uses neural networks for complex tasks."
    },
    {
        "document_name": "paper3.pdf",
        "page_number": 2,
        "chunk_index": 2,
        "text": "Climate change affects global temperatures."
    }
]

texts = [chunk["text"] for chunk in chunks]

embeddings = generate_embeddings(texts)

store = VectorStore()
store.add_chunks(chunks, embeddings)

question = "How do computers learn from data?"

query_embedding = generate_embeddings([question])[0]

results = store.search(query_embedding, top_k=2)

for result in results:
    print("\nSimilarity:", result["score"])
    print("Document:", result["chunk"]["document_name"])
    print("Page:", result["chunk"]["page_number"])
    print("Text:", result["chunk"]["text"])
