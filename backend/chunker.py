
def chunk_pages(pages, document_name, chunk_size=1000, overlap=150):
    chunks = []
    chunk_index = 0

    for page in pages:
        text = page["text"]
        page_number = page["page_number"]

        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            # Try to avoid cutting a word in half
            if end < len(text):
                boundary = text.rfind(" ", start, end)

                if boundary > start:
                    end = boundary

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "document_name": document_name,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "text": chunk_text
                })

                chunk_index += 1

            if end >= len(text):
                break

            next_start = end - overlap

# Move forward to the next word boundary
            next_space = text.find(" ", next_start)

            if next_space != -1:
                 start = next_space + 1
            else:
                start = next_start

    return chunks
