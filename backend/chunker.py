
import re


UNIT_PATTERN = re.compile(
    r"^\s*UNIT\s*[-–—:]?\s*(I{1,3}|IV|V|[1-5])\s*$",
    re.IGNORECASE
)

ROMAN_TO_NUMBER = {
    "I": 1,
    "II": 2,
    "III": 3,
    "IV": 4,
    "V": 5,
}


SECTION_TYPES = {
    "abstract": "abstract",
    "introduction": "introduction",
    "related work": "related_work",
    "literature review": "related_work",
    "background": "background",
    "methodology": "methodology",
    "methods": "methodology",
    "materials and methods": "methodology",
    "experiments": "experiments",
    "experimental setup": "experiments",
    "results": "results",
    "discussion": "discussion",
    "conclusion": "conclusion",
    "future work": "future_work",
    "references": "references",
    "reference": "references",
    "bibliography": "references",
    "textbooks": "textbooks",
    "text books": "textbooks",
    "reference books": "textbooks",
    "recommended books": "textbooks",
    "acknowledgements": "acknowledgements",
    "acknowledgments": "acknowledgements",
}


def normalize_heading(line):
    """Normalize a possible heading for classification."""

    line = line.strip()
    line = re.sub(r"^[\d.]+\s*", "", line)
    line = re.sub(r"^[IVX]+\.\s*", "", line, flags=re.IGNORECASE)

    return re.sub(r"\s+", " ", line).strip(" .:-").casefold()


def detect_heading(line):
    """Return heading metadata, or None if the line is not a heading."""

    line = line.strip()

    if not line or len(line) > 100:
        return None

    unit_match = UNIT_PATTERN.match(line)

    if unit_match:
        roman = unit_match.group(1).upper()
        number = ROMAN_TO_NUMBER.get(
            roman,
            int(roman) if roman.isdigit() else None
        )

        return {
            "title": line,
            "type": "unit",
            "unit": number,
        }

    normalized = normalize_heading(line)

    if normalized in SECTION_TYPES:
        return {
            "title": line,
            "type": SECTION_TYPES[normalized],
            "unit": None,
        }

    # Numbered academic headings, e.g. "1. INTRODUCTION"
    numbered = re.match(
        r"^(?:\d+(?:\.\d+)*|[IVX]+)\.\s+(.+)$",
        line,
        re.IGNORECASE
    )

    if numbered:
        title = numbered.group(1).strip()
        normalized = normalize_heading(title)

        # Avoid interpreting numbered bibliography entries
        # or long descriptive lines as section headings.
        is_heading = (
            len(line) <= 80
            and len(title.split()) <= 8
            and "," not in title
            and not title.endswith((".", ";", ":"))
        )

        if is_heading:
            return {
                "title": line,
                "type": SECTION_TYPES.get(normalized, "other"),
                "unit": None,
            }

    # Unnumbered uppercase headings, e.g. "PROBLEM STATEMENT"
    if (
        len(line) <= 70
        and line.isupper()
        and len(line.split()) <= 10
        and re.search(r"[A-Z]", line)
    ):
        return {
            "title": line,
            "type": SECTION_TYPES.get(normalized, "other"),
            "unit": None,
        }

    return None


def split_long_paragraph(paragraph, chunk_size):
    """Split long paragraphs at word boundaries."""

    words = paragraph.split()
    parts = []
    current = ""

    for word in words:
        candidate = f"{current} {word}".strip()

        if len(candidate) > chunk_size and current:
            parts.append(current)
            current = word
        else:
            current = candidate

    if current:
        parts.append(current)

    return parts


def split_into_sections(
    text,
    current_section=None,
    current_type="general",
    current_unit=None
):
    """Split page text using recognized heading lines."""

    sections = []
    lines = text.splitlines()

    section_title = current_section
    section_type = current_type
    unit = current_unit
    content = []

    def save_section():
        section_text = "\n".join(content).strip()

        if section_text:
            sections.append({
                "section_title": section_title,
                "section_type": section_type,
                "unit": unit,
                "text": section_text,
            })

    for line in lines:
        heading = detect_heading(line)

        if heading:
            save_section()

            section_title = heading["title"]
            section_type = heading["type"]

            # Preserve unit number only for actual unit headings.
            # Every other heading resets the previous unit.
            if heading["type"] == "unit":
                unit = heading["unit"]
            else:
                unit = None

            content = [line]

        else:
            content.append(line)

    save_section()

    return sections, section_title, section_type, unit


def chunk_pages(pages, document_name, chunk_size=1000, overlap=150):
    """Create document-aware chunks while preserving metadata."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size.")

    chunks = []
    chunk_index = 0

    current_section = None
    current_type = "general"
    current_unit = None

    for page in pages:
        text = page["text"].strip()
        page_number = page["page_number"]

        if not text:
            continue

        sections, current_section, current_type, current_unit = (
            split_into_sections(
                text,
                current_section,
                current_type,
                current_unit,
            )
        )

        for section in sections:
            paragraphs = re.split(r"\n\s*\n", section["text"])

            units = []

            for paragraph in paragraphs:
                paragraph = paragraph.strip()

                if not paragraph:
                    continue

                units.extend(
                    split_long_paragraph(paragraph, chunk_size)
                )

            current_text = ""

            for unit_text in units:
                candidate = (
                    f"{current_text}\n\n{unit_text}"
                    if current_text else unit_text
                )

                if len(candidate) <= chunk_size:
                    current_text = candidate
                    continue

                if current_text:
                    chunks.append({
                        "document_name": document_name,
                        "page_number": page_number,
                        "chunk_index": chunk_index,
                        "section_title": section["section_title"],
                        "section_type": section["section_type"],
                        "unit": section["unit"],
                        "text": current_text,
                    })
                    chunk_index += 1

                overlap_text = (
                    current_text[-overlap:].strip()
                    if overlap and current_text else ""
                )

                if overlap_text and " " in overlap_text:
                    overlap_text = overlap_text.split(" ", 1)[1]

                available = chunk_size - len(unit_text) - 2

                if available > 0:
                    overlap_text = overlap_text[-available:].strip()
                else:
                    overlap_text = ""

                current_text = (
                    f"{overlap_text}\n\n{unit_text}"
                    if overlap_text else unit_text
                )

            if current_text:
                chunks.append({
                    "document_name": document_name,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "section_title": section["section_title"],
                    "section_type": section["section_type"],
                    "unit": section["unit"],
                    "text": current_text,
                })
                chunk_index += 1

    return chunks
