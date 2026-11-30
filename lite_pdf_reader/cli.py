"""Command line interface: `litepdf` (alias: `lite-pdf-reader`)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Settings
from .embed import get_embedder
from .pipeline import Document, EmptyDocumentError, get_or_build_index
from .rag import stream_answer


def _load(paths: list[Path]) -> list[Document]:
    docs = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"No such file: {path}")
        docs.append(Document.from_path(path))
    return docs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="litepdf", description="Lite-PDF-Reader: talk to your papers."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Build (or refresh) the local index")
    p_index.add_argument("pdfs", nargs="+", type=Path)

    p_ask = sub.add_parser("ask", help="Ask a single question")
    p_ask.add_argument("question")
    p_ask.add_argument("--pdf", nargs="+", type=Path, required=True)

    p_chat = sub.add_parser("chat", help="Interactive chat loop")
    p_chat.add_argument("--pdf", nargs="+", type=Path, required=True)

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    paths = args.pdfs if args.command == "index" else args.pdf

    try:
        docs = _load(paths)
        store = get_or_build_index(docs, settings)
    except (FileNotFoundError, EmptyDocumentError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"indexed {len(store)} chunks from {len(docs)} file(s)")
    if args.command == "index":
        return 0

    embedder = get_embedder(settings)
    history: list[dict] = []

    def ask(question: str) -> str:
        hits = store.search(embedder.encode([question])[0], settings.top_k)
        parts: list[str] = []
        for token in stream_answer(question, hits, settings, history):
            print(token, end="", flush=True)
            parts.append(token)
        print("\n")
        return "".join(parts)

    if args.command == "ask":
        ask(args.question)
        return 0

    print("Type your question ('exit' to quit).\n")
    while True:
        try:
            question = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question.lower() in {"exit", "quit", ":q"}:
            return 0
        answer = ask(question)
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    raise SystemExit(main())