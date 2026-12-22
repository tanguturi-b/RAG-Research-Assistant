
import re


def split_long_paragraph(paragraph, chunk_size):
    """Split an oversized paragraph at word boundaries."""

    words = paragraph.split()
    parts = []
    current = []

    for word in words:
        candidate = " ".join(current + [word])

        if len(candidate) > chunk_size and current:
            parts.append(" ".join(current))
            current = [word]
        else:
            current.append(word)

    if current:
        parts.append(" ".join(current))

    return parts


def chunk_pages(pages, document_name, chunk_size=1000, overlap=150):
    """Create paragraph-aware chunks while preserving page metadata."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size.")

    chunks = []
    chunk_index = 0

    for page in pages:
        text = page["text"].strip()
        page_number = page["page_number"]

        if not text:
            continue

        # Separate text into paragraphs.
        paragraphs = re.split(r"\n\s*\n", text)

        # Split paragraphs that exceed the chunk size.
        units = []

        for paragraph in paragraphs:
            paragraph = paragraph.strip()

            if not paragraph:
                continue

            if len(paragraph) > chunk_size:
                units.extend(
                    split_long_paragraph(paragraph, chunk_size)
                )
            else:
                units.append(paragraph)

        current_text = ""

        for unit in units:
            candidate = (
                f"{current_text}\n\n{unit}"
                if current_text else unit
            )

            if len(candidate) <= chunk_size:
                current_text = candidate
                continue

            if current_text:
                chunks.append({
                    "document_name": document_name,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "text": current_text
                })

                chunk_index += 1

                # Preserve a small amount of context.
                overlap_text = current_text[-overlap:] if overlap else ""

                if overlap_text:
                    first_space = overlap_text.find(" ")

                    if first_space != -1:
                        overlap_text = overlap_text[first_space + 1:]

                # Make sure overlap never causes the chunk to exceed its limit.
                available_space = chunk_size - len(unit) - 2

                if available_space > 0 and overlap_text:
                    overlap_text = overlap_text[-available_space:].strip()

                    # Avoid starting overlap in the middle of a word.
                    first_space = overlap_text.find(" ")

                    if first_space != -1:
                        overlap_text = overlap_text[first_space + 1:]
                else:
                    overlap_text = ""

                current_text = (
                    f"{overlap_text}\n\n{unit}"
                    if overlap_text else unit
                )

            else:
                current_text = unit

        if current_text:
            chunks.append({
                "document_name": document_name,
                "page_number": page_number,
                "chunk_index": chunk_index,
                "text": current_text
            })

            chunk_index += 1

    return chunks
