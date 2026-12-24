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


def test_generate_embeddings_serializes_concurrent_inference(monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    import backend.embeddings as embeddings_module

    state_lock = threading.Lock()
    active_tokenizer = 0
    max_tokenizer = 0
    active_session = 0
    max_session = 0

    class FakeEncoding:
        ids = [101, 102]
        attention_mask = [1, 1]
        type_ids = [0, 0]

    class SlowTokenizer:
        def encode_batch(self, sentences):
            nonlocal active_tokenizer, max_tokenizer
            with state_lock:
                active_tokenizer += 1
                max_tokenizer = max(max_tokenizer, active_tokenizer)
            try:
                time.sleep(0.02)
                return [FakeEncoding() for _ in sentences]
            finally:
                with state_lock:
                    active_tokenizer -= 1

    class SlowSession:
        def run(self, output_names, feeds):
            nonlocal active_session, max_session
            batch_size = feeds["input_ids"].shape[0]
            with state_lock:
                active_session += 1
                max_session = max(max_session, active_session)
            try:
                time.sleep(0.02)
                return [np.ones((batch_size, 2, 4), dtype=np.float32)]
            finally:
                with state_lock:
                    active_session -= 1

    monkeypatch.setattr(embeddings_module, "tokenizer", SlowTokenizer())
    monkeypatch.setattr(embeddings_module, "session", SlowSession())

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(generate_embeddings, [["a"], ["b"], ["c"], ["d"]]))

    assert all(result.shape == (1, 4) for result in results)
    assert max_tokenizer == 1
    assert max_session == 1