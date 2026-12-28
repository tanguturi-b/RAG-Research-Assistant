from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer

from backend.reranker import DEFAULT_MODEL_DIR, Reranker


class Metadata:
    def __init__(self, name):
        self.name = name


class MockSession:
    def __init__(self, batches):
        self.batches = iter(batches)
        self.calls = []

    def get_inputs(self):
        return [
            Metadata("input_ids"),
            Metadata("attention_mask"),
            Metadata("token_type_ids"),
        ]

    def get_outputs(self):
        return [Metadata("logits")]

    def run(self, output_names, feeds):
        self.calls.append((output_names, feeds))
        scores = next(self.batches)
        return [np.asarray(scores, dtype=np.float32).reshape(-1, 1)]


@pytest.fixture
def tokenizer():
    return Tokenizer.from_file(str(DEFAULT_MODEL_DIR / "tokenizer.json"))


def candidate(name, text=None, score=None):
    result = {
        "chunk": {
            "document_name": f"{name}.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "text": text if text is not None else name,
        }
    }
    if score is not None:
        result["score"] = score
    return result


def test_model_loading_and_input_output_validation(monkeypatch, tokenizer):
    session = MockSession([[1.0]])
    created = {}

    def fake_inference_session(path, providers, sess_options=None):
        created["path"] = path
        created["providers"] = providers
        created["sess_options"] = sess_options
        return session

    monkeypatch.setattr(
        "backend.reranker.ort.InferenceSession",
        fake_inference_session,
    )

    reranker = Reranker(tokenizer=tokenizer)

    assert Path(created["path"]).parts[-2:] == ("onnx", "model.onnx")
    assert created["providers"] == ["CPUExecutionProvider"]
    assert created["sess_options"] is not None
    assert created["sess_options"].intra_op_num_threads == 1
    assert created["sess_options"].inter_op_num_threads == 1
    assert created["sess_options"].enable_cpu_mem_arena is False
    assert created["sess_options"].enable_mem_pattern is False
    assert reranker.session is session


@pytest.mark.parametrize(
    "inputs",
    [
        [Metadata("input_ids"), Metadata("attention_mask")],
        [Metadata("input_ids"), Metadata("attention_mask"), Metadata("wrong")],
    ],
)
def test_missing_expected_inputs_rejected(inputs, tokenizer):
    class InvalidSession(MockSession):
        def get_inputs(self):
            return inputs

    with pytest.raises(ValueError, match="missing expected inputs"):
        Reranker(session=InvalidSession([[1.0]]), tokenizer=tokenizer)


def test_missing_logits_output_rejected(tokenizer):
    class InvalidSession(MockSession):
        def get_outputs(self):
            return [Metadata("wrong")]

    with pytest.raises(ValueError, match="does not provide output 'logits'"):
        Reranker(session=InvalidSession([[1.0]]), tokenizer=tokenizer)


def test_correct_paired_encoding(tokenizer):
    session = MockSession([[1.0]])
    reranker = Reranker(session=session, tokenizer=tokenizer)

    reranker.rerank("query", [candidate("single", "passage")])

    _, feeds = session.calls[0]
    input_ids = feeds["input_ids"]
    attention_mask = feeds["attention_mask"]
    type_ids = feeds["token_type_ids"]

    assert input_ids.shape == attention_mask.shape == type_ids.shape
    assert input_ids[0, 0] == 101
    assert 102 in input_ids[0]
    assert set(type_ids[0].tolist()) <= {0, 1}
    assert np.array_equal(attention_mask, (input_ids != 0).astype(np.int64))


def test_single_candidate(tokenizer):
    session = MockSession([[2.5]])
    reranker = Reranker(session=session, tokenizer=tokenizer)

    original = candidate("one", "passage", score=0.1)
    result = reranker.rerank("query", [original])

    assert result[0]["reranker_score"] == pytest.approx(2.5)
    assert result[0]["chunk"] == original["chunk"]
    assert result[0]["score"] == 0.1


def test_multiple_candidates_sort_by_score(tokenizer):
    session = MockSession([[0.25], [3.0], [-1.0]])
    reranker = Reranker(session=session, tokenizer=tokenizer)

    result = reranker.rerank(
        "query",
        [candidate("low"), candidate("high"), candidate("negative")],
    )

    assert [item["chunk"]["document_name"] for item in result] == [
        "high.pdf",
        "low.pdf",
        "negative.pdf",
    ]


def test_batch_processing(tokenizer):
    session = MockSession([[1.0, 2.0], [3.0]])
    reranker = Reranker(session=session, tokenizer=tokenizer)

    reranker.rerank("query", [candidate(str(i)) for i in range(3)], batch_size=2)

    assert len(session.calls) == 2
    assert session.calls[0][1]["input_ids"].shape[0] == 2
    assert session.calls[1][1]["input_ids"].shape[0] == 1


def test_top_k_behaviour(tokenizer):
    session = MockSession([[1.0], [4.0], [2.0]])
    reranker = Reranker(session=session, tokenizer=tokenizer)

    result = reranker.rerank(
        "query",
        [candidate("one"), candidate("three"), candidate("two")],
        top_k=2,
    )

    assert len(result) == 2
    assert [item["chunk"]["document_name"] for item in result] == [
        "three.pdf",
        "two.pdf",
    ]


def test_empty_candidates(tokenizer):
    reranker = Reranker(session=MockSession([]), tokenizer=tokenizer)

    assert reranker.rerank("query", []) == []


@pytest.mark.parametrize(
    ("query", "top_k", "batch_size", "error"),
    [
        ("", None, 8, ValueError),
        ("query", 0, 8, ValueError),
        ("query", None, 0, ValueError),
        ("query", True, 8, TypeError),
        ("query", None, True, TypeError),
    ],
)
def test_invalid_arguments(query, top_k, batch_size, error, tokenizer):
    reranker = Reranker(session=MockSession([[1.0]]), tokenizer=tokenizer)

    with pytest.raises(error):
        reranker.rerank(
            query,
            [candidate("one")],
            top_k=top_k,
            batch_size=batch_size,
        )


def test_stable_ties(tokenizer):
    session = MockSession([[1.0], [1.0], [1.0]])
    reranker = Reranker(session=session, tokenizer=tokenizer)

    result = reranker.rerank(
        "query",
        [candidate("first"), candidate("second"), candidate("third")],
    )

    assert [item["chunk"]["document_name"] for item in result] == [
        "first.pdf",
        "second.pdf",
        "third.pdf",
    ]


def test_original_candidates_unchanged(tokenizer):
    original = candidate("one", "passage", score=0.1)
    original_copy = {
        "chunk": dict(original["chunk"]),
        "score": original["score"],
    }
    reranker = Reranker(session=MockSession([[1.0]]), tokenizer=tokenizer)

    reranker.rerank("query", [original])

    assert original == original_copy


@pytest.mark.parametrize("bad_logits", [[np.nan], [np.inf]])
def test_non_finite_output_rejected(bad_logits, tokenizer):
    reranker = Reranker(session=MockSession([bad_logits]), tokenizer=tokenizer)

    with pytest.raises(ValueError, match="non-finite"):
        reranker.rerank("query", [candidate("one")])


@pytest.mark.parametrize(
    "candidates",
    [
        [None],
        [{}],
        [{"chunk": {}}],
        [{"chunk": {"text": ""}}],
    ],
)
def test_malformed_candidates_rejected(candidates, tokenizer):
    reranker = Reranker(session=MockSession([[1.0]]), tokenizer=tokenizer)

    with pytest.raises((TypeError, ValueError)):
        reranker.rerank("query", candidates)


def test_rerank_serializes_concurrent_inference(tokenizer):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    state_lock = threading.Lock()
    active_tokenizer = 0
    max_tokenizer = 0
    active_session = 0
    max_session = 0

    class SlowTokenizer:
        def enable_truncation(self, max_length):
            pass

        def enable_padding(self, length=None):
            pass

        def encode_batch(self, pairs):
            nonlocal active_tokenizer, max_tokenizer
            with state_lock:
                active_tokenizer += 1
                max_tokenizer = max(max_tokenizer, active_tokenizer)
            try:
                time.sleep(0.02)

                class Enc:
                    ids = [101, 102]
                    attention_mask = [1, 1]
                    type_ids = [0, 0]

                return [Enc() for _ in pairs]
            finally:
                with state_lock:
                    active_tokenizer -= 1

    class SlowSession(MockSession):
        def __init__(self):
            super().__init__([])

        def run(self, output_names, feeds):
            nonlocal active_session, max_session
            batch_size = feeds["input_ids"].shape[0]
            with state_lock:
                active_session += 1
                max_session = max(max_session, active_session)
            try:
                time.sleep(0.02)
                return [np.ones((batch_size, 1), dtype=np.float32)]
            finally:
                with state_lock:
                    active_session -= 1

    reranker = Reranker(session=SlowSession(), tokenizer=SlowTokenizer())

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(reranker.rerank, f"q-{i}", [candidate(f"p-{i}")])
            for i in range(4)
        ]
        results = [future.result() for future in futures]

    assert all(len(res) == 1 for res in results)
    assert max_tokenizer == 1
    assert max_session == 1
