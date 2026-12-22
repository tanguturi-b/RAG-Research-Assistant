import numpy as np

from backend.embeddings import generate_embeddings


def test_embedding_output_shape():
    sentences = [
        "Machine learning learns from data.",
        "Deep learning uses neural networks."
    ]

    embeddings = generate_embeddings(sentences)

    assert embeddings.shape == (2, 384)


def test_embeddings_are_normalized():
    sentences = [
        "Artificial intelligence is useful.",
        "Computer science studies computation."
    ]

    embeddings = generate_embeddings(sentences)

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-5)


def test_similar_sentences_have_higher_similarity():
    sentences = [
        "Machine learning helps computers learn from data.",
        "Computers learn patterns using machine learning.",
        "Climate change affects global temperatures."
    ]

    embeddings = generate_embeddings(sentences)

    related_similarity = np.dot(embeddings[0], embeddings[1])
    unrelated_similarity = np.dot(embeddings[0], embeddings[2])

    assert related_similarity > unrelated_similarity