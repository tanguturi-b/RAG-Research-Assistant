
import os
from uuid import uuid4

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from backend.pdf_reader import extract_text
from backend.chunker import chunk_pages
from backend.embeddings import generate_embeddings
from backend.vector_store import VectorStore


app = FastAPI()

# Shared in-memory vector store
vector_store = VectorStore()


class SearchRequest(BaseModel):
    question: str
    top_k: int = 5


@app.get("/")
def home():
    return {"message": "RAG Research Assistant is running!"}


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file."
        )

    # Save PDF using a unique filename
    os.makedirs("data/uploads", exist_ok=True)

    file_path = os.path.join(
        "data/uploads",
        f"{uuid4().hex}.pdf"
    )

    try:
        content = await file.read()

        with open(file_path, "wb") as buffer:
            buffer.write(content)

        # 1. Extract text from PDF
        pages = extract_text(file_path)

        # 2. Create chunks
        chunks = chunk_pages(pages, file.filename)

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No readable text found in this PDF."
            )

        # 3. Generate embeddings
        texts = [chunk["text"] for chunk in chunks]
        embeddings = generate_embeddings(texts)

        # 4. Store embeddings in FAISS
        vector_store.add_chunks(chunks, embeddings)

        return {
            "filename": file.filename,
            "total_pages": len(pages),
            "total_chunks": len(chunks),
            "indexed_chunks": len(chunks),
            "message": "PDF processed and indexed successfully."
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"PDF processing failed: {str(error)}"
        )


@app.post("/search")
def search_documents(request: SearchRequest):

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    if vector_store.index.ntotal == 0:
        raise HTTPException(
            status_code=400,
            detail="Upload a PDF before searching."
        )

    # Generate question embedding
    query_embedding = generate_embeddings(
        [request.question]
    )[0]

    # Retrieve relevant chunks
    results = vector_store.search(
        query_embedding,
        top_k=request.top_k
    )

    return {
        "question": request.question,
        "results": results
    }
