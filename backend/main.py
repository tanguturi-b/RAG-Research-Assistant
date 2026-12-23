
import os
import logging
from contextlib import asynccontextmanager
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field, field_validator

from backend.pdf_reader import extract_text
from backend.chunker import chunk_pages
from backend.embeddings import generate_embeddings
from backend.vector_store import VectorStore
from backend.retrieval_service import RetrievalService
from backend.answer_service import AnswerService
from backend.llm_client import (
    OllamaClient,
    OllamaClientError,
    OllamaUnavailableError,
    OllamaTimeoutError,
    OllamaHTTPError,
    OllamaResponseError,
)
try:
    from backend.reranker import Reranker
except Exception as exc:
    Reranker = None
    logging.getLogger(__name__).exception(
        "Optional reranker import failed: %s",
        exc,
    )

from backend.database import DATABASE_PATH, initialize_database
from backend.document_manager import (
    register_document,
    get_document,
    list_documents,
    update_document_status,
    delete_document,
)
from backend.document_manager import (
    get_chunks_for_document,
    save_chunks,
    delete_chunks,
)
from backend.embedding_storage import (
    DEFAULT_EMBEDDING_ROOT,
    save_document_embeddings,
    delete_document_embeddings,
)
from backend.restoration_service import RestorationService


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPLOAD_ROOT = PROJECT_ROOT / "data" / "uploads"


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    restoration_service.restore()
    yield


app = FastAPI(lifespan=lifespan)
logger = logging.getLogger(__name__)

# Shared in-memory vector store
vector_store = VectorStore()
retrieval_service = RetrievalService(
    vector_store,
    generate_embeddings
)

def initialize_optional_reranker():
    if Reranker is None:
        retrieval_service.reranker = None
        return
    try:
        retrieval_service.reranker = Reranker()
    except Exception as exc:
        logger.exception("Optional reranker initialization failed: %s", exc)
        retrieval_service.reranker = None


initialize_optional_reranker()

llm_client = OllamaClient()
answer_service = AnswerService(llm_client=llm_client)
restoration_service = RestorationService(
    vector_store,
    retrieval_service,
    db_path=DATABASE_PATH,
    list_documents=list_documents,
    get_chunks_for_document=get_chunks_for_document,
    embedding_root=DEFAULT_EMBEDDING_ROOT,
)


class SearchRequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)


class AnswerRequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("top_k", mode="before")
    @classmethod
    def reject_boolean_top_k(cls, value):
        if isinstance(value, bool):
            raise ValueError("top_k must be an integer")
        return value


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


def validate_stored_filename(stored_filename):
    if not isinstance(stored_filename, str) or not stored_filename:
        raise ValueError("Invalid stored filename.")
    if "/" in stored_filename or "\\" in stored_filename:
        raise ValueError("Invalid stored filename.")
    if stored_filename in (".", ".."):
        raise ValueError("Invalid stored filename.")
    windows_name = PureWindowsPath(stored_filename).name
    if windows_name != stored_filename or Path(stored_filename).suffix.lower() != ".pdf":
        raise ValueError("Invalid stored filename.")
    return stored_filename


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

        # Persist chunks and embeddings before marking the document completed.
        save_chunks(document_id, chunks)
        sqlite_chunks = get_chunks_for_document(document_id)
        chunk_ids = [chunk["chunk_id"] for chunk in sqlite_chunks]
        save_document_embeddings(
            document_id,
            embeddings,
            chunk_ids=chunk_ids,
        )

        # 4. Store embeddings in the NumPy vector store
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
        try:
            delete_document_embeddings(document_id)
        except Exception:
            pass
        try:
            delete_chunks(document_id)
        except Exception:
            pass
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

    if not vector_store.chunks:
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


@app.post("/answer")
def answer_question(request: AnswerRequest):

    if not isinstance(request.question, str) or not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    if not vector_store.chunks:
        raise HTTPException(
            status_code=400,
            detail="Upload a PDF before searching."
        )

    try:
        if getattr(retrieval_service, "reranker", None) is not None:
            retrieved_results = retrieval_service.reranked_search(
                request.question,
                top_k=request.top_k,
                candidate_k=max(request.top_k * 3, 30),
            )
        else:
            retrieved_results = retrieval_service.search(
                request.question,
                top_k=request.top_k,
            )
    except RuntimeError as error:
        logger.exception("Retrieval failed")
        raise HTTPException(
            status_code=500,
            detail="Retrieval failed."
        )
    except Exception as error:
        logger.exception("Retrieval failed")
        raise HTTPException(
            status_code=500,
            detail="Retrieval failed."
        )

    try:
        return answer_service.generate_answer(
            request.question,
            retrieved_results,
        )
    except OllamaUnavailableError as error:
        logger.exception("Ollama unavailable")
        raise HTTPException(status_code=503, detail="Ollama is unavailable.")
    except OllamaTimeoutError as error:
        logger.exception("Ollama request timed out")
        raise HTTPException(status_code=504, detail="Ollama request timed out.")
    except (OllamaHTTPError, OllamaResponseError) as error:
        logger.exception("Ollama generation failed")
        raise HTTPException(status_code=502, detail="Ollama generation failed.")
    except OllamaClientError as error:
        logger.exception("Ollama client failed")
        raise HTTPException(status_code=502, detail="Ollama generation failed.")
    except Exception as error:
        logger.exception("Answer generation failed")
        raise HTTPException(
            status_code=500,
            detail="Answer generation failed."
        )


@app.delete("/documents/{document_id}")
def delete_document_endpoint(document_id: str):
    document = get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    if document.get("status") == "processing":
        raise HTTPException(
            status_code=409,
            detail="Document is currently processing.",
        )

    try:
        stored_filename = validate_stored_filename(document["stored_filename"])
    except (KeyError, ValueError):
        logger.error("Invalid stored_filename for document %s", document_id)
        raise HTTPException(status_code=400, detail="Invalid stored filename.")

    upload_path = (UPLOAD_ROOT / stored_filename).resolve()
    try:
        upload_root = UPLOAD_ROOT.resolve()
        if upload_path.parent != upload_root:
            raise ValueError("Stored PDF is outside upload directory.")
    except (OSError, ValueError):
        logger.error("Unsafe upload path for document %s", document_id)
        raise HTTPException(status_code=400, detail="Invalid stored filename.")

    if not upload_path.is_file():
        logger.error("Uploaded PDF missing for document %s", document_id)
        raise HTTPException(status_code=500, detail="Document cleanup failed.")

    try:
        delete_document_embeddings(document_id)
        upload_path.unlink()
        if not delete_document(document_id):
            raise RuntimeError("Document database record could not be deleted.")
    except Exception as error:
        logger.exception("Document cleanup failed for %s", document_id)
        raise HTTPException(status_code=500, detail="Document cleanup failed.") from error

    remaining_completed = [
        item
        for item in list_documents()
        if item.get("status") == "completed"
    ]
    try:
        restoration_result = restoration_service.restore()
    except Exception as error:
        logger.exception("Index restoration failed after deleting %s", document_id)
        raise HTTPException(status_code=500, detail="Document cleanup failed.") from error

    if (
        restoration_result.get("skipped_documents", 0) > 0
        or restoration_result.get("restored_documents", 0)
        != len(remaining_completed)
    ):
        logger.error(
            "Index restoration incomplete after deleting %s: %s",
            document_id,
            restoration_result,
        )
        raise HTTPException(status_code=500, detail="Document cleanup failed.")

    return {
        "document_id": document_id,
        "status": "deleted",
    }
