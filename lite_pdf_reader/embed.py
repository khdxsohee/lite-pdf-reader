"""Embedding backends: any OpenAI-compatible API, or a local sentence-transformers model."""
from __future__ import annotations

import time
from functools import lru_cache
from typing import Protocol

import numpy as np
from openai import OpenAI

from .config import Settings


def normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalise so a dot product == cosine similarity."""
    matrix = np.asarray(matrix, dtype="float32")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class Embedder(Protocol):
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


class APIEmbedder:
    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        if not api_key:
            raise ValueError(
                "Missing API key. Set LITEPDF_API_KEY or use LITEPDF_EMBED_BACKEND=local."
            )
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.dim = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 64):
            batch = texts[start : start + 64]
            for attempt in range(3):
                try:
                    resp = self.client.embeddings.create(model=self.model, input=batch)
                    vectors.extend(item.embedding for item in resp.data)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(1.5 * (attempt + 1))
        matrix = normalize(np.array(vectors, dtype="float32"))
        self.dim = int(matrix.shape[1])
        return matrix


@lru_cache(maxsize=2)
def _load_local(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer  # heavy import, kept lazy
    except ImportError as exc:
        raise ImportError(
            "Local embeddings need an extra dependency. Run: pip install -e '.[local]'"
        ) from exc
    return SentenceTransformer(model_name)


class LocalEmbedder:
    """Free + offline. Install with: pip install -e '.[local]'"""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model = _load_local(model_name)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts, batch_size=32, convert_to_numpy=True, show_progress_bar=False
        )
        return normalize(vectors)


def get_embedder(settings: Settings) -> Embedder:
    if settings.embed_backend == "local":
        return LocalEmbedder(settings.embed_model)
    return APIEmbedder(settings.embed_api_key, settings.embed_base_url, settings.embed_model)