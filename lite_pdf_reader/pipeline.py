"""Ingest documents and cache the resulting index on disk."""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from .chunk import chunk_pages
from .config import Settings
from .embed import Embedder, get_embedder
from .pdf import extract_pages
from .store import VectorStore


class EmptyDocumentError(RuntimeError):
    """Raised when a PDF has no extractable text (usually a scan)."""


@dataclass(frozen=True)
class Document:
    name: str
    data: bytes

    @classmethod
    def from_path(cls, path: Path) -> "Document":
        return cls(name=path.name, data=path.read_bytes())


def index_key(docs: list[Document], settings: Settings) -> str:
    """Cache key = file contents + chunking config + embedding model."""
    hasher = hashlib.sha256()
    for doc in sorted(docs, key=lambda d: d.name):
        hasher.update(doc.name.encode("utf-8"))
        hasher.update(hashlib.sha256(doc.data).digest())
    hasher.update(
        f"{settings.chunk_size}|{settings.chunk_overlap}|"
        f"{settings.embed_backend}|{settings.embed_model}".encode("utf-8")
    )
    return hasher.hexdigest()[:16]


def build_index(
    docs: list[Document], settings: Settings, embedder: Embedder | None = None
) -> VectorStore:
    chunks = []
    for doc in docs:
        pages = extract_pages(BytesIO(doc.data))
        chunks.extend(chunk_pages(pages, doc.name, settings.chunk_size, settings.chunk_overlap))

    if not chunks:
        raise EmptyDocumentError(
            "No selectable text found. This looks like a scanned PDF — OCR is needed "
            "(see the roadmap in the README)."
        )

    embedder = embedder or get_embedder(settings)
    matrix = embedder.encode([c.text for c in chunks])
    meta = {
        "dim": int(matrix.shape[1]),
        "embed_backend": settings.embed_backend,
        "embed_model": settings.embed_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "sources": [d.name for d in docs],
        "created_at": time.time(),
    }
    return VectorStore(chunks=chunks, matrix=matrix, meta=meta)


def get_or_build_index(
    docs: list[Document], settings: Settings, embedder: Embedder | None = None
) -> VectorStore:
    directory = settings.index_dir / index_key(docs, settings)
    if (directory / "index.json").exists():
        try:
            return VectorStore.load(directory)
        except Exception:
            pass  # cache is disposable — rebuild on any problem
    store = build_index(docs, settings, embedder)
    store.save(directory)
    return store