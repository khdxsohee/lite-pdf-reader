import hashlib

import numpy as np

from lite_pdf_reader.chunk import Chunk
from lite_pdf_reader.config import Settings
from lite_pdf_reader.embed import normalize
from lite_pdf_reader.pipeline import Document, index_key
from lite_pdf_reader.store import VectorStore

DIM = 64


class HashEmbedder:
    """Deterministic offline embedder so CI never needs an API key."""

    dim = DIM

    def encode(self, texts):
        rows = []
        for text in texts:
            vec = np.zeros(DIM, dtype="float32")
            for token in text.lower().split():
                idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % DIM
                vec[idx] += 1.0
            rows.append(vec)
        return normalize(np.array(rows))


def _store() -> VectorStore:
    texts = ["apple banana fruit", "engine piston motor", "invoice total amount"]
    chunks = [Chunk(id=str(i), source="doc.pdf", page=i + 1, text=t) for i, t in enumerate(texts)]
    return VectorStore(chunks, HashEmbedder().encode(texts), {"dim": DIM})


def test_search_finds_the_right_chunk():
    hits = _store().search(HashEmbedder().encode(["apple fruit"])[0], top_k=1)
    assert len(hits) == 1
    assert hits[0].chunk.page == 1
    assert hits[0].score > 0.5


def test_save_and_load_roundtrip(tmp_path):
    store = _store()
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert len(loaded) == len(store)
    assert np.allclose(loaded.matrix, store.matrix)
    assert loaded.chunks[0].text == store.chunks[0].text


def test_index_key_changes_with_content():
    settings = Settings.from_env()
    a = index_key([Document("a.pdf", b"hello")], settings)
    b = index_key([Document("a.pdf", b"hello world")], settings)
    assert a != b