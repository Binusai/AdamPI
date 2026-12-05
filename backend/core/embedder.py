"""Thread-safe singleton local embedder using sentence-transformers (all-MiniLM-L6-v2)."""

from __future__ import annotations

import hashlib
import os
import re
import threading
from pathlib import Path
from typing import Optional

import numpy as np

EMBEDDING_DIM = 384
DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
LOCAL_MODEL_DIR = (
    Path(__file__).resolve().parent.parent.parent / ".hf_cache" / "all-MiniLM-L6-v2"
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class SharedEmbedder:
    """Singleton wrapper around all-MiniLM-L6-v2 returning L2-normalized float32 vectors."""

    _instance: Optional["SharedEmbedder"] = None
    _lock: threading.Lock = threading.Lock()

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model = None
        self._model_lock = threading.Lock()

    @classmethod
    def get_instance(cls, model_name: str = DEFAULT_MODEL_NAME) -> "SharedEmbedder":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls(model_name=model_name)
        return cls._instance

    def _use_offline_fallback(self) -> bool:
        return os.getenv("NEUROROUTE_OFFLINE_EMBEDDER", "false").lower() == "true"

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        with self._model_lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                if (
                    self.model_name == DEFAULT_MODEL_NAME
                    and LOCAL_MODEL_DIR.exists()
                ):
                    self._model = SentenceTransformer(
                        str(LOCAL_MODEL_DIR), local_files_only=True
                    )
                else:
                    self._model = SentenceTransformer(self.model_name)

    def _hash_embed(self, texts: list[str]) -> np.ndarray:
        """Deterministic feature-hashing fallback ONLY when NEUROROUTE_OFFLINE_EMBEDDER=true."""
        matrix = np.zeros((len(texts), EMBEDDING_DIM), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(text.lower())
            if not tokens:
                matrix[row_idx, 0] = 1.0
                continue
            ngrams = list(tokens) + [
                f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)
            ]
            for gram in ngrams:
                digest = hashlib.sha256(gram.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % EMBEDDING_DIM
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                matrix[row_idx, bucket] += sign
            norm = float(np.linalg.norm(matrix[row_idx]))
            if norm > 0.0:
                matrix[row_idx] /= norm
            else:
                matrix[row_idx, 0] = 1.0
        return matrix

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of strings into L2-normalized float32 embeddings."""
        if not texts:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

        if self._use_offline_fallback():
            return self._hash_embed(texts)

        self._ensure_model()
        assert self._model is not None
        vecs = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        return (arr / norms).astype(np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        """Encode a single string into a 1D L2-normalized float32 vector."""
        return self.encode([text])[0]
