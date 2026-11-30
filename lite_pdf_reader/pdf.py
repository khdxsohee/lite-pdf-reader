"""PDF → clean text, one entry per page (so citations stay exact)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import BinaryIO

from pypdf import PdfReader

_SPACES = re.compile(r"[ \t\u00a0]+")
_NEWLINES = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class Page:
    number: int  # 1-based
    text: str


def _clean(text: str) -> str:
    text = text.replace("\r", "\n")
    text = _SPACES.sub(" ", text)
    return _NEWLINES.sub("\n\n", text).strip()


def extract_pages(stream: BinaryIO) -> list[Page]:
    reader = PdfReader(stream)
    pages: list[Page] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:  # a single broken page shouldn't kill the whole file
            raw = ""
        pages.append(Page(number=i, text=_clean(raw)))
    return pages