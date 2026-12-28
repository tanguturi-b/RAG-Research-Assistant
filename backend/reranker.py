"""Standalone ONNX cross-encoder reranking."""

from __future__ import annotations

import json
import math
from pathlib import Path
from threading import RLock
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from backend.config import (
    ONNX_ENABLE_MEM_ARENA,
    ONNX_ENABLE_MEM_PATTERN,
    ONNX_INTER_OP_THREADS,
    ONNX_INTRA_OP_THREADS,
    RERANKER_BATCH_SIZE,
    RERANKER_MODEL_DIR,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = RERANKER_MODEL_DIR


class Reranker:
    """Score query-passage pairs with a local ONNX cross-encoder."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        session: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
        tokenizer_path = self.model_dir / "tokenizer.json"
        model_path = self.model_dir / "onnx" / "model.onnx"

        if tokenizer is None:
            if not tokenizer_path.is_file():
                raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")
            self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        else:
            self.tokenizer = tokenizer

        if session is None:
            if not model_path.is_file():
                raise FileNotFoundError(f"ONNX model file not found: {model_path}")
            session_options = ort.SessionOptions()
            session_options.intra_op_num_threads = ONNX_INTRA_OP_THREADS
            session_options.inter_op_num_threads = ONNX_INTER_OP_THREADS
            session_options.enable_cpu_mem_arena = ONNX_ENABLE_MEM_ARENA
            session_options.enable_mem_pattern = ONNX_ENABLE_MEM_PATTERN
            self.session = ort.InferenceSession(
                str(model_path),
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )
        else:
            self.session = session

        input_names = [item.name for item in self.session.get_inputs()]
        missing_inputs = [
            name
            for name in ("input_ids", "attention_mask", "token_type_ids")
            if name not in input_names
        ]
        if missing_inputs:
            raise ValueError(
                "ONNX reranker model is missing expected inputs: "
                + ", ".join(missing_inputs)
            )

        output_names = [item.name for item in self.session.get_outputs()]
        if "logits" not in output_names:
            raise ValueError("ONNX reranker model does not provide output 'logits'.")

        self.max_sequence_length = self._determine_max_sequence_length()
        self.tokenizer.enable_truncation(self.max_sequence_length)
        self.tokenizer.enable_padding(length=None)
        # Leaf lock serializing shared tokenizer and ONNX session inference.
        self._inference_lock = RLock()

    def _determine_max_sequence_length(self) -> int:
        limits: list[int] = []

        tokenizer_config_path = self.model_dir / "tokenizer_config.json"
        if tokenizer_config_path.is_file():
            try:
                with tokenizer_config_path.open("r", encoding="utf-8") as source:
                    tokenizer_config = json.load(source)
            except (json.JSONDecodeError, OSError):
                tokenizer_config = {}
            value = tokenizer_config.get("model_max_length")
            if isinstance(value, int) and not isinstance(value, bool) and 0 < value < 1_000_000:
                limits.append(value)

        model_config_path = self.model_dir / "config.json"
        if model_config_path.is_file():
            try:
                with model_config_path.open("r", encoding="utf-8") as source:
                    model_config = json.load(source)
            except (json.JSONDecodeError, OSError):
                model_config = {}
            value = model_config.get("max_position_embeddings")
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                limits.append(value)

        if not limits:
            raise ValueError(
                "Could not determine reranker maximum sequence length from "
                "tokenizer_config.json or config.json."
            )
        return min(limits)

    @staticmethod
    def _validate_candidates(candidates: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        if isinstance(candidates, (str, bytes, Mapping)):
            raise TypeError("candidates must be an iterable of candidate dictionaries.")
        try:
            candidate_list = list(candidates)
        except TypeError as exc:
            raise TypeError("candidates must be an iterable of candidate dictionaries.") from exc

        for index, candidate in enumerate(candidate_list):
            if not isinstance(candidate, Mapping):
                raise TypeError(f"Candidate {index} must be a dictionary.")
            chunk = candidate.get("chunk")
            if not isinstance(chunk, Mapping):
                raise TypeError(f"Candidate {index} has a missing or invalid 'chunk'.")
            text = chunk.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Candidate {index} chunk text must be non-empty.")
        return candidate_list

    def rerank(
        self,
        query: str,
        candidates: Sequence[Mapping[str, Any]],
        top_k: int | None = None,
        batch_size: int = RERANKER_BATCH_SIZE,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if isinstance(top_k, bool) or (top_k is not None and not isinstance(top_k, int)):
            raise TypeError("top_k must be a positive integer or None.")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be a positive integer.")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        candidate_list = self._validate_candidates(candidates)
        if not candidate_list:
            return []

        scored: list[tuple[int, dict[str, Any]]] = []
        for batch_start in range(0, len(candidate_list), batch_size):
            batch = candidate_list[batch_start : batch_start + batch_size]
            passages = [candidate["chunk"]["text"] for candidate in batch]
            with self._inference_lock:
                encodings = self.tokenizer.encode_batch(
                    [(query, passage) for passage in passages]
                )

                lengths = {len(encoding.ids) for encoding in encodings}
                if len(lengths) != 1:
                    raise RuntimeError(
                        "Tokenizer batch did not return equally padded sequences."
                    )

                input_ids = np.asarray(
                    [encoding.ids for encoding in encodings],
                    dtype=np.int64,
                )
                attention_mask = np.asarray(
                    [encoding.attention_mask for encoding in encodings],
                    dtype=np.int64,
                )
                type_ids = np.asarray(
                    [encoding.type_ids for encoding in encodings],
                    dtype=np.int64,
                )

                outputs = self.session.run(
                    ["logits"],
                    {
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "token_type_ids": type_ids,
                    },
                )
            if not outputs:
                raise RuntimeError("ONNX reranker session returned no logits.")

            logits = np.asarray(outputs[0]).reshape(-1)
            if logits.size != len(batch):
                raise RuntimeError(
                    "ONNX reranker logits count does not match candidate batch size."
                )
            if not np.isfinite(logits).all():
                raise ValueError("ONNX reranker returned non-finite logits.")

            for offset, (candidate, score) in enumerate(zip(batch, logits)):
                # Shallow copy wrapper + nested chunk/ranks dicts instead of deepcopy.
                reranked = dict(candidate)
                reranked["chunk"] = dict(candidate["chunk"])
                if isinstance(candidate.get("retriever_ranks"), Mapping):
                    reranked["retriever_ranks"] = dict(candidate["retriever_ranks"])
                reranked["reranker_score"] = float(score)
                scored.append((batch_start + offset, reranked))

        # Python's sort is stable, preserving original candidate order for ties.
        scored.sort(key=lambda item: item[1]["reranker_score"], reverse=True)
        if top_k is not None:
            scored = scored[:top_k]
        return [candidate for _, candidate in scored]
