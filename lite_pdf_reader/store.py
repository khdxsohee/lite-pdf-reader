"""A tiny, dependency-free vector store (numpy + JSON on disk)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .chunk import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self, chunks: list[Chunk], matrix: np.ndarray, meta: dict) -> None:
        self.chunks = chunks
        self.matrix = matrix
        self.meta = meta

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[Hit]:
        if not self.chunks:
            return []
        q = np.asarray(query_vector, dtype="float32").reshape(-1)
        q = q / (np.linalg.norm(q) or 1.0)
        scores = self.matrix @ q
        k = min(top_k, len(self.chunks))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [Hit(chunk=self.chunks[i], score=float(scores[i])) for i in idx]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.matrix)
        payload = {"meta": self.meta, "chunks": [asdict(c) for c in self.chunks]}
        (directory / "index.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        payload = json.loads((directory / "index.json").read_text(encoding="utf-8"))
        matrix = np.load(directory / "vectors.npy")
        chunks = [Chunk(**c) for c in payload["chunks"]]
        if len(chunks) != matrix.shape[0]:
            raise ValueError("Corrupt index. Delete the .litepdf folder and re-index.")
        return cls(chunks=chunks, matrix=matrix, meta=payload["meta"])