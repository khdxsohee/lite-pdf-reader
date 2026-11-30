"""Retrieval → prompt → streamed, cited answer."""
from __future__ import annotations

from collections.abc import Iterator

from openai import OpenAI

from .config import Settings
from .store import Hit

SYSTEM_PROMPT = """You are Lite-PDF-Reader, a precise assistant that answers questions about PDF documents.

Rules:
1. Answer ONLY from the context excerpts in the user message. Each excerpt is labelled
   with its source file and page number.
2. Cite every claim inline as [filename.pdf p. 3]. Never invent a citation or a page number.
3. If the answer is not in the context, say clearly that you could not find it in the
   document(s), and suggest what the user could search for instead.
4. Be concise. Use markdown (lists, tables, bold) when it improves readability.
5. Reply in the language the user wrote in.
"""

MAX_CONTEXT_CHARS = 12_000
MAX_HISTORY_MESSAGES = 6


def format_context(hits: list[Hit]) -> str:
    blocks: list[str] = []
    used = 0
    for hit in hits:
        block = f"[{hit.chunk.source} p. {hit.chunk.page}]\n{hit.chunk.text}"
        if used + len(block) > MAX_CONTEXT_CHARS:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n---\n\n".join(blocks) if blocks else "(no context retrieved)"


def stream_answer(
    question: str,
    hits: list[Hit],
    settings: Settings,
    history: list[dict] | None = None,
) -> Iterator[str]:
    client = OpenAI(api_key=settings.api_key, base_url=settings.base_url)

    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in (history or [])[-MAX_HISTORY_MESSAGES:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append(
        {
            "role": "user",
            "content": f"Context excerpts:\n\n{format_context(hits)}\n\nQuestion: {question}",
        }
    )

    stream = client.chat.completions.create(
        model=settings.chat_model,
        messages=messages,
        temperature=0.2,
        stream=True,
    )
    for event in stream:
        if not event.choices:
            continue
        delta = event.choices[0].delta.content
        if delta:
            yield delta