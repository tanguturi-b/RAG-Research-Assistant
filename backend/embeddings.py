
import threading
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from backend.config import EMBEDDING_MODEL_DIR


# Load the tokenizer
tokenizer = Tokenizer.from_file(
    str(EMBEDDING_MODEL_DIR / "tokenizer.json")
)

# Load the ONNX model
session = ort.InferenceSession(
    str(EMBEDDING_MODEL_DIR / "model.onnx"),
    providers=["CPUExecutionProvider"]
)

# Leaf lock serializing shared tokenizer and ONNX session inference process-wide.
_inference_lock = threading.RLock()



def generate_embeddings(sentences):

    with _inference_lock:
        # Convert all sentences into tokens
        encodings = tokenizer.encode_batch(sentences)

        # Prepare model inputs
        input_ids = np.array(
            [encoding.ids for encoding in encodings],
            dtype=np.int64
        )

        attention_mask = np.array(
            [encoding.attention_mask for encoding in encodings],
            dtype=np.int64
        )

        token_type_ids = np.array(
            [encoding.type_ids for encoding in encodings],
            dtype=np.int64
        )

        # Run the ONNX model
        outputs = session.run(
            ["last_hidden_state"],
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids
            }
        )

    token_embeddings = outputs[0]

    # Mean pooling
    mask = attention_mask[:, :, np.newaxis]

    sum_embeddings = np.sum(
        token_embeddings * mask, axis=1
    )

    sum_mask = np.sum(mask, axis=1)

    embeddings = sum_embeddings / np.maximum(sum_mask, 1)

    # Normalize each embedding
    norms = np.linalg.norm(
        embeddings, axis=1, keepdims=True
    )

    embeddings = embeddings / np.maximum(norms, 1e-12)

    return embeddings
