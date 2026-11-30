from lite_pdf_reader.chunk import chunk_pages, split_text
from lite_pdf_reader.pdf import Page


def test_empty_text():
    assert split_text("   \n  ") == []


def test_short_text_is_one_chunk():
    assert split_text("Hello world.", size=500, overlap=50) == ["Hello world."]


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(300))
    chunks = split_text(text, size=300, overlap=60)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    assert all(c.strip() for c in chunks)


def test_invalid_overlap():
    try:
        split_text("a" * 100, size=50, overlap=50)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_page_numbers_are_preserved():
    pages = [Page(1, "First page text."), Page(2, "Second page text.")]
    chunks = chunk_pages(pages, source="doc.pdf", size=100, overlap=10)
    assert [c.page for c in chunks] == [1, 2]
    assert all(c.source == "doc.pdf" for c in chunks)