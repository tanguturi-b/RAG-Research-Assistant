
import os
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field

from backend.pdf_reader import extract_text
from backend.chunker import chunk_pages
from backend.embeddings import generate_embeddings
from backend.vector_store import VectorStore
from backend.retrieval_service import RetrievalService

from backend.database import initialize_database
from backend.document_manager import (
    register_document,
    get_document,
    list_documents,
    update_document_status
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    yield


app = FastAPI(lifespan=lifespan)

# Shared in-memory vector store
vector_store = VectorStore()
retrieval_service = RetrievalService(
    vector_store,
    generate_embeddings
)


class SearchRequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)


def public_document(document):
    """Return document details without exposing the stored file path."""

    if document is None:
        return None

    return {
        "document_id": document["document_id"],
        "filename": document["filename"],
        "total_pages": document["total_pages"],
        "total_chunks": document["total_chunks"],
        "status": document["status"],
        "uploaded_at": document["uploaded_at"],
        "error_message": document["error_message"]
    }


@app.get("/")
def home():
    return {
        "message": "Research Intelligence Assistant is running!"
    }


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file."
        )

    document_id = uuid4().hex
    stored_filename = f"{document_id}.pdf"

    os.makedirs("data/uploads", exist_ok=True)

    file_path = os.path.join(
        "data/uploads",
        stored_filename
    )

    # Register document before processing
    register_document(
        document_id=document_id,
        filename=file.filename,
        stored_filename=stored_filename,
        status="processing"
    )

    try:
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="The uploaded PDF is empty."
            )

        with open(file_path, "wb") as buffer:
            buffer.write(content)

        # 1. Extract text
        pages = extract_text(file_path)

        # 2. Create chunks
        chunks = chunk_pages(pages, file.filename)

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No readable text found in this PDF."
            )

        # Attach document ID to every chunk
        for chunk in chunks:
            chunk["document_id"] = document_id

        # 3. Generate embeddings
        texts = [chunk["text"] for chunk in chunks]
        embeddings = generate_embeddings(texts)

        # 4. Store embeddings in FAISS
        vector_store.add_chunks(chunks, embeddings)
        retrieval_service.refresh()

        # 5. Update document status
        update_document_status(
            document_id=document_id,
            status="completed",
            total_pages=len(pages),
            total_chunks=len(chunks)
        )

        return {
            "document_id": document_id,
            "filename": file.filename,
            "total_pages": len(pages),
            "total_chunks": len(chunks),
            "status": "completed",
            "message": "PDF processed and indexed successfully."
        }

    except HTTPException as error:
        update_document_status(
            document_id=document_id,
            status="failed",
            error_message=str(error.detail)
        )
        raise

    except Exception as error:
        update_document_status(
            document_id=document_id,
            status="failed",
            error_message=str(error)
        )

        raise HTTPException(
            status_code=500,
            detail=f"PDF processing failed: {str(error)}"
        )

    finally:
        await file.close()


@app.get("/documents")
def get_all_documents():

    documents = list_documents()

    return {
        "total_documents": len(documents),
        "documents": [
            public_document(document)
            for document in documents
        ]
    }


@app.get("/documents/{document_id}")
def get_document_details(document_id: str):

    document = get_document(document_id)

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    return public_document(document)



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

    try:
        results = retrieval_service.search(
            request.question,
            top_k=request.top_k
        )

        return {
            "question": request.question,
            "retrieval_method": "hybrid",
            "results": results
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Search failed: {str(error)}"
        )
