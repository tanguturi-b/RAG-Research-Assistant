import threading
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from backend.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL_DIR,
    ONNX_ENABLE_MEM_ARENA,
    ONNX_ENABLE_MEM_PATTERN,
    ONNX_INTER_OP_THREADS,
    ONNX_INTRA_OP_THREADS,
)


def _build_session_options() -> ort.SessionOptions:
    options = ort.SessionOptions()
    options.intra_op_num_threads = ONNX_INTRA_OP_THREADS
    options.inter_op_num_threads = ONNX_INTER_OP_THREADS
    options.enable_cpu_mem_arena = ONNX_ENABLE_MEM_ARENA
    options.enable_mem_pattern = ONNX_ENABLE_MEM_PATTERN
    return options


# Single module-level tokenizer & ONNX session to prevent duplicate model loading.
tokenizer = Tokenizer.from_file(
    str(EMBEDDING_MODEL_DIR / "tokenizer.json")
)

session = ort.InferenceSession(
    str(EMBEDDING_MODEL_DIR / "model.onnx"),
    sess_options=_build_session_options(),
    providers=["CPUExecutionProvider"],
)

# Leaf lock serializing shared tokenizer and ONNX session inference process-wide.
_inference_lock = threading.RLock()


def generate_embeddings(sentences, batch_size: int | None = None):
    texts = list(sentences)
    if not texts:
        return np.empty((0, 384), dtype=np.float32)

    effective_batch_size = EMBEDDING_BATCH_SIZE if batch_size is None else batch_size
    if isinstance(effective_batch_size, bool) or not isinstance(effective_batch_size, int):
        raise TypeError("batch_size must be a positive integer.")
    if effective_batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    total = len(texts)
    result = None

    for start in range(0, total, effective_batch_size):
        batch = texts[start : start + effective_batch_size]
        with _inference_lock:
            encodings = tokenizer.encode_batch(batch)

            input_ids = np.asarray(
                [encoding.ids for encoding in encodings],
                dtype=np.int64,
            )
            attention_mask = np.asarray(
                [encoding.attention_mask for encoding in encodings],
                dtype=np.int64,
            )
            token_type_ids = np.asarray(
                [encoding.type_ids for encoding in encodings],
                dtype=np.int64,
            )

            outputs = session.run(
                ["last_hidden_state"],
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "token_type_ids": token_type_ids,
                },
            )

        token_embeddings = np.asarray(outputs[0], dtype=np.float32)
        # Cast mask to float32 to avoid float32 * int64 -> float64 promotion.
        mask = attention_mask[:, :, np.newaxis].astype(np.float32, copy=False)

        sum_embeddings = np.sum(token_embeddings * mask, axis=1, dtype=np.float32)
        sum_mask = np.sum(mask, axis=1, dtype=np.float32)

        np.maximum(sum_mask, np.float32(1.0), out=sum_mask)
        sum_embeddings /= sum_mask

        norms = np.linalg.norm(sum_embeddings, axis=1, keepdims=True)
        np.maximum(norms, np.float32(1e-12), out=norms)
        sum_embeddings /= norms

        if result is None:
            result = np.empty((total, sum_embeddings.shape[1]), dtype=np.float32)
        result[start : start + len(batch)] = sum_embeddings

    return result
