
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

# Load tokenizer
tokenizer = Tokenizer.from_file(
    "models/all-MiniLM-L6-v2/tokenizer.json"
)

# Load ONNX model
session = ort.InferenceSession(
    "models/all-MiniLM-L6-v2/model.onnx",
    providers=["CPUExecutionProvider"]
)


def generate_embedding(sentence):
    # Convert sentence into tokens
    encoding = tokenizer.encode(sentence)

    # Prepare inputs
    input_ids = np.array([encoding.ids], dtype=np.int64)
    attention_mask = np.array(
        [encoding.attention_mask], dtype=np.int64
    )
    token_type_ids = np.array(
        [encoding.type_ids], dtype=np.int64
    )

    # Run ONNX model
    outputs = session.run(
        ["last_hidden_state"],
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids
        }
    )

    # Mean pooling
    token_embeddings = outputs[0]
    mask = attention_mask[:, :, np.newaxis]

    summed = np.sum(token_embeddings * mask, axis=1)
    counts = np.sum(mask, axis=1)

    embedding = summed / np.maximum(counts, 1)

    # Normalize
    norm = np.linalg.norm(embedding, axis=1, keepdims=True)
    embedding = embedding / np.maximum(norm, 1e-12)

    return embedding[0]


def cosine_similarity(vector1, vector2):
    return np.dot(vector1, vector2)


# Three test sentences
sentence1 = "Machine learning helps computers learn from data."

sentence2 = "Computers can learn patterns using machine learning."

sentence3 = "The weather is sunny today."

# Generate embeddings
embedding1 = generate_embedding(sentence1)
embedding2 = generate_embedding(sentence2)
embedding3 = generate_embedding(sentence3)

# Compare similarities
similarity_12 = cosine_similarity(embedding1, embedding2)
similarity_13 = cosine_similarity(embedding1, embedding3)

print("Similarity between sentence 1 and 2:", similarity_12)
print("Similarity between sentence 1 and 3:", similarity_13)

print("\nExpected relationship:")
print("Sentence 1 and 2 should be more similar than sentence 1 and 3.")

print("\nTest passed:", similarity_12 > similarity_13)
