# 📄 Lite-pdf-reader

**Talk to your papers.** Upload a PDF, ask anything , every answer comes with a page-level citation.

*Lite* means it: no LangChain, no vector database, no Docker-compose stack , ~600 lines of Python and a numpy matrix.


![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

> **Naming note:** the repo/distribution is `lite-pdf-reader`, the import package is
> `lite_pdf_reader` (hyphens aren't legal in Python identifiers), the CLI is `litepdf`,
> and environment variables use the `LITEPDF_` prefix.

## ✨ Features

- **Real citations** , answers point to `[file.pdf p. 3]`, and you can inspect the exact excerpts.
- **Any LLM** , OpenAI, Groq, OpenRouter, or **Ollama** (fully local, zero cost).
- **Free embeddings** , switch to `local` and embeddings run on your machine.
- **Smart caching** , indexes are content-hashed and saved to disk; re-opening a PDF is instant.
- **Multi-PDF** , ask across several documents at once.
- **Three interfaces** , Streamlit UI, CLI, and a Python API.
- **Tested** , pytest + ruff + GitHub Actions on Python 3.10–3.12.

## 🚀 Quickstart

```bash
git clone https://github.com/khdxsohee/lite-pdf-reader.git
cd lite-pdf-reader
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
cp .env.example .env      # add your API key
streamlit run app.py
````

Open [http://localhost:8501](http://localhost:8501).

### 💸 Run it for free (Ollama)

```bash
ollama pull llama3.1
ollama serve
pip install -e ".[local]"
```

`.env`:

```bash
LITEPDF_API_KEY=ollama
LITEPDF_BASE_URL=http://localhost:11434/v1
LITEPDF_CHAT_MODEL=llama3.1
LITEPDF_EMBED_BACKEND=local
```

## ⌨️ CLI

```bash
litepdf index report.pdf
litepdf ask "What are the key risks?" --pdf report.pdf
litepdf chat --pdf report.pdf notes.pdf
```

(`lite-pdf-reader` works as an alias for `litepdf`.)

## 🐍 Python API

```python
from pathlib import Path
from lite_pdf_reader.config import Settings
from lite_pdf_reader.embed import get_embedder
from lite_pdf_reader.pipeline import Document, get_or_build_index
from lite_pdf_reader.rag import stream_answer

settings = Settings.from_env()
docs = [Document.from_path(Path("report.pdf"))]
store = get_or_build_index(docs, settings)

embedder = get_embedder(settings)
hits = store.search(embedder.encode(["summarise the conclusion"])[0], settings.top_k)
print("".join(stream_answer("summarise the conclusion", hits, settings)))
```

## 🧠 How it works

```
PDF ─▶ extract text per page ─▶ overlapping chunks (page-aligned)
    ─▶ embeddings ─▶ numpy vector store (cached in .litepdf/<hash>/)

question ─▶ embed ─▶ cosine top-k ─▶ labelled context ─▶ LLM ─▶ streamed answer + citations
```

Chunks never cross page boundaries, so a citation is always exact , not a guess.

## ⚙️ Configuration

| Variable                | Default                     | Description                    |
| ----------------------- | --------------------------- | ------------------------------ |
| `LITEPDF_API_KEY`       | –                           | API key for the chat provider  |
| `LITEPDF_BASE_URL`      | `https://api.openai.com/v1` | Any OpenAI-compatible endpoint |
| `LITEPDF_CHAT_MODEL`    | `gpt-4o-mini`               | Chat model                     |
| `LITEPDF_EMBED_BACKEND` | `api`                       | `api` or `local`               |
| `LITEPDF_EMBED_MODEL`   | `text-embedding-3-small`    | Embedding model                |
| `LITEPDF_CHUNK_SIZE`    | `1200`                      | Characters per chunk           |
| `LITEPDF_CHUNK_OVERLAP` | `200`                       | Overlap between chunks         |
| `LITEPDF_TOP_K`         | `5`                         | Excerpts per question          |
| `LITEPDF_INDEX_DIR`     | `.litepdf`                  | Disk cache location            |

## 🐳 Docker

```bash
docker build -t lite-pdf-reader .
docker run -p 8501:8501 --env-file .env lite-pdf-reader
```

## 🧪 Tests

```bash
pip install -e ".[dev]"
pytest -q && ruff check .
```

Tests use a deterministic offline embedder , no API key required.

## 🗺️ Roadmap

* [ ] OCR for scanned PDFs (`ocrmypdf` / Tesseract)
* [ ] Hybrid search (BM25 + vectors) and a reranker
* [ ] Click-a-citation → jump to the rendered page
* [ ] Persistent chat sessions and export to Markdown
* [ ] DOCX / PPTX / URL support

## 🔒 Privacy

PDFs are parsed locally. With `LITEPDF_EMBED_BACKEND=local` **and** Ollama, nothing ever leaves your machine. `.env` and `.litepdf/` are git-ignored.
