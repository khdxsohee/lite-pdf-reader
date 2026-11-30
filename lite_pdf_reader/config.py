"""Environment-driven configuration."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEFAULT_EMBED_MODELS = {
    "api": "text-embedding-3-small",
    "local": "sentence-transformers/all-MiniLM-L6-v2",
}


def _get(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    chat_model: str
    embed_backend: str          # "api" | "local"
    embed_model: str
    embed_api_key: str
    embed_base_url: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    index_dir: Path

    def __post_init__(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("LITEPDF_CHUNK_OVERLAP must be smaller than LITEPDF_CHUNK_SIZE")
        if self.embed_backend not in {"api", "local"}:
            raise ValueError("LITEPDF_EMBED_BACKEND must be 'api' or 'local'")

    @classmethod
    def from_env(cls) -> "Settings":
        api_key = _get("LITEPDF_API_KEY") or _get("OPENAI_API_KEY")
        base_url = _get("LITEPDF_BASE_URL", "https://api.openai.com/v1")
        backend = _get("LITEPDF_EMBED_BACKEND", "api").lower()
        return cls(
            api_key=api_key,
            base_url=base_url,
            chat_model=_get("LITEPDF_CHAT_MODEL", "gpt-4o-mini"),
            embed_backend=backend,
            embed_model=_get("LITEPDF_EMBED_MODEL", DEFAULT_EMBED_MODELS[backend]),
            # Embeddings can live on a different provider than chat (e.g. Groq + OpenAI).
            embed_api_key=_get("LITEPDF_EMBED_API_KEY") or api_key,
            embed_base_url=_get("LITEPDF_EMBED_BASE_URL") or base_url,
            chunk_size=int(_get("LITEPDF_CHUNK_SIZE", "1200")),
            chunk_overlap=int(_get("LITEPDF_CHUNK_OVERLAP", "200")),
            top_k=int(_get("LITEPDF_TOP_K", "5")),
            index_dir=Path(_get("LITEPDF_INDEX_DIR", ".litepdf")),
        )