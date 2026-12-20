
from pypdf import PdfReader


def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    pages_text = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        pages_text.append({
            "page_number": page_number,
            "text": page_text,
        })

    return pages_text
