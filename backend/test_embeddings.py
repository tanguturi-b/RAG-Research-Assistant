
from backend.embeddings import generate_embeddings

sentences = [
    "Machine learning helps computers learn from data.",
    "Deep learning uses neural networks.",
    "Climate change affects global temperatures."
]

embeddings = generate_embeddings(sentences)

print("Number of sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)

for index, embedding in enumerate(embeddings):
    print(f"Sentence {index + 1}:")
    print("Embedding length:", len(embedding))
    print("Vector norm:", sum(embedding ** 2) ** 0.5)
