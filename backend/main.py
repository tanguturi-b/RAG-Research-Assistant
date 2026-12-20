
from fastapi import FastAPI, UploadFile, File
from backend.pdf_reader import extract_text
from backend.chunker import chunk_pages
import shutil

app = FastAPI()


@app.get("/")
def home():
    return {"message": "RAG Research Assistant is running!"}


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):

    file_path = "uploaded.pdf"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    pages = extract_text(file_path)

    chunks = chunk_pages(pages, file.filename)

    return {
        "filename": file.filename,
        "total_pages": len(pages),
        "total_chunks": len(chunks),
        "chunks": chunks
    }
