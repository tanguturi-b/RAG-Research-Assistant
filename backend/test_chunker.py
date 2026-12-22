
import pytest

from backend.chunker import chunk_pages


def test_chunker_preserves_document_and_page_information():
    pages = [
        {
            "page_number": 1,
            "text": "Introduction to Automata.\n\nAlphabets and strings."
        }
    ]

    chunks = chunk_pages(pages, "paper.pdf")

    assert len(chunks) == 1
    assert chunks[0]["document_name"] == "paper.pdf"
    assert chunks[0]["page_number"] == 1
    assert chunks[0]["chunk_index"] == 0


def test_chunker_keeps_small_paragraphs_together():
    pages = [
        {
            "page_number": 1,
            "text": (
                "UNIT - I\n\n"
                "Introduction to Finite Automata.\n\n"
                "Alphabets, Strings and Languages."
            )
        }
    ]

    chunks = chunk_pages(pages, "paper.pdf")

    assert len(chunks) == 1
    assert "UNIT - I" in chunks[0]["text"]
    assert "Alphabets, Strings and Languages." in chunks[0]["text"]


def test_chunker_splits_large_content():
    pages = [
        {
            "page_number": 1,
            "text": " ".join(["automata"] * 500)
        }
    ]

    chunks = chunk_pages(
        pages,
        "paper.pdf",
        chunk_size=200,
        overlap=30
    )

    assert len(chunks) > 1
    assert all(len(chunk["text"]) <= 200 for chunk in chunks)


def test_chunker_skips_empty_pages():
    pages = [
        {"page_number": 1, "text": ""},
        {"page_number": 2, "text": "   "}
    ]

    chunks = chunk_pages(pages, "paper.pdf")

    assert chunks == []


def test_chunker_rejects_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_pages([], "paper.pdf", chunk_size=0)


def test_chunker_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_pages([], "paper.pdf", chunk_size=100, overlap=100)
