
import pytest

from backend.chunker import chunk_pages


def test_chunker_preserves_document_and_page_information():
    pages = [{
        "page_number": 1,
        "text": "Introduction to Automata.\n\nAlphabets and strings."
    }]

    chunks = chunk_pages(pages, "paper.pdf")

    assert len(chunks) == 1
    assert chunks[0]["document_name"] == "paper.pdf"
    assert chunks[0]["page_number"] == 1
    assert chunks[0]["chunk_index"] == 0


def test_chunker_keeps_small_paragraphs_together():
    pages = [{
        "page_number": 1,
        "text": (
            "UNIT - I\n\n"
            "Introduction to Finite Automata.\n\n"
            "Alphabets, Strings and Languages."
        )
    }]

    chunks = chunk_pages(pages, "paper.pdf")

    assert len(chunks) == 1
    assert chunks[0]["unit"] == 1
    assert "Alphabets, Strings and Languages." in chunks[0]["text"]


def test_chunker_splits_large_content():
    pages = [{
        "page_number": 1,
        "text": " ".join(["automata"] * 500)
    }]

    chunks = chunk_pages(
        pages, "paper.pdf", chunk_size=200, overlap=30
    )

    assert len(chunks) > 1
    assert all(len(chunk["text"]) <= 200 for chunk in chunks)


def test_chunker_skips_empty_pages():
    pages = [
        {"page_number": 1, "text": ""},
        {"page_number": 2, "text": "   "}
    ]

    assert chunk_pages(pages, "paper.pdf") == []


def test_chunker_rejects_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_pages([], "paper.pdf", chunk_size=0)


def test_chunker_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_pages([], "paper.pdf", chunk_size=100, overlap=100)


def test_research_paper_headings_are_detected():
    pages = [{
        "page_number": 1,
        "text": (
            "Abstract\n\nThis paper studies retrieval.\n\n"
            "1. INTRODUCTION\n\nWe introduce our approach.\n\n"
            "2. METHODOLOGY\n\nWe describe the method.\n\n"
            "3. RESULTS\n\nThe results are presented.\n\n"
            "REFERENCES\n\nReference entry one."
        )
    }]

    chunks = chunk_pages(pages, "research.pdf")

    types = [chunk["section_type"] for chunk in chunks]

    assert "abstract" in types
    assert "introduction" in types
    assert "methodology" in types
    assert "results" in types
    assert "references" in types


def test_syllabus_units_are_detected():
    pages = [{
        "page_number": 1,
        "text": (
            "UNIT - I\n\nFinite Automata.\n\n"
            "UNIT - II\n\nRegular Expressions."
        )
    }]

    chunks = chunk_pages(pages, "syllabus.pdf")

    assert any(chunk["unit"] == 1 for chunk in chunks)
    assert any(chunk["unit"] == 2 for chunk in chunks)


def test_unit_context_continues_across_pages():
    pages = [
        {"page_number": 1, "text": "UNIT - III\n\nFirst topic."},
        {"page_number": 2, "text": "Second topic continues here."}
    ]

    chunks = chunk_pages(pages, "syllabus.pdf")

    assert all(chunk["unit"] == 3 for chunk in chunks)


def test_references_reset_unit_metadata():
    pages = [{
        "page_number": 1,
        "text": (
            "UNIT - V\n\nFinal unit content.\n\n"
            "REFERENCES\n\nReference book details."
        )
    }]

    chunks = chunk_pages(pages, "syllabus.pdf")

    reference_chunks = [
        chunk for chunk in chunks
        if chunk["section_type"] == "references"
    ]

    assert reference_chunks
    assert all(chunk["unit"] is None for chunk in reference_chunks)


def test_unstructured_pdf_uses_general_section():
    pages = [{
        "page_number": 1,
        "text": "This is ordinary text.\n\nAnother paragraph."
    }]

    chunks = chunk_pages(pages, "notes.pdf")

    assert len(chunks) == 1
    assert chunks[0]["section_type"] == "general"


def test_chunk_indices_are_sequential():
    pages = [{
        "page_number": 1,
        "text": " ".join(["research"] * 500)
    }]

    chunks = chunk_pages(
        pages, "paper.pdf", chunk_size=200, overlap=30
    )

    assert [chunk["chunk_index"] for chunk in chunks] == list(
        range(len(chunks))
    )

def test_textbooks_heading_resets_unit():
    pages = [{
        "page_number": 1,
        "text": (
            "UNIT - V\n\nFinal unit content.\n\n"
            "TEXTBOOKS\n\nRecommended book details."
        )
    }]

    chunks = chunk_pages(pages, "syllabus.pdf")

    textbook_chunks = [
        chunk for chunk in chunks
        if chunk["section_type"] == "textbooks"
    ]

    assert textbook_chunks
    assert all(chunk["unit"] is None for chunk in textbook_chunks)


def test_reference_books_heading_is_detected():
    pages = [{
        "page_number": 1,
        "text": "REFERENCE BOOKS\n\nAdditional reading material."
    }]

    chunks = chunk_pages(pages, "syllabus.pdf")

    assert chunks[0]["section_type"] == "textbooks"


def test_numbered_bibliography_entry_is_not_a_heading():
    pages = [{
        "page_number": 1,
        "text": (
            "REFERENCES\n\n"
            "1. Introduction to Automata Theory, Languages, "
            "and Computation, John E. Hopcroft."
        )
    }]

    chunks = chunk_pages(pages, "research.pdf")

    assert len(chunks) == 1
    assert chunks[0]["section_type"] == "references"

