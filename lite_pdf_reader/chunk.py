"""Text → overlapping chunks. Chunks never cross a page boundary."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .pdf import Page

# Sentence-ish boundaries (incl. Urdu full stop / question mark) and blank lines.
_SPLIT = re.compile(r"(?<=[.!?\u06d4\u061f])\s+|\n{2,}")


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    page: int
    text: str


def _hard_split(text: str, size: int, overlap: int) -> list[str]:
    step = max(1, size - overlap)
    return [text[i : i + size] for i in range(0, len(text), step) if text[i : i + size].strip()]


def split_text(text: str, size: int = 1200, overlap: int = 200) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    if len(text) <= size:
        return [text]

    pieces = [p.strip() for p in _SPLIT.split(text) if p and p.strip()]
    out: list[str] = []
    current = ""

    for piece in pieces:
        if len(piece) > size:  # a giant sentence with no punctuation
            if current:
                out.append(current)
                current = ""
            out.extend(_hard_split(piece, size, overlap))
            continue

        candidate = f"{current} {piece}".strip()
        if len(candidate) <= size:
            current = candidate
        else:
            out.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail} {piece}".strip()
            if len(current) > size:
                current = piece

    if current:
        out.append(current)
    return out


def chunk_pages(pages: list[Page], source: str, size: int = 1200, overlap: int = 200) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        for i, piece in enumerate(split_text(page.text, size, overlap)):
            chunks.append(
                Chunk(id=f"{source}::p{page.number}::c{i}", source=source, page=page.number, text=piece)
            )
    return chunks