
import hashlib
import hmac
import logging
import asyncio
import re
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path, PureWindowsPath
from typing import Literal
from urllib.parse import quote
from uuid import uuid4

from fastapi import Depends, FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator, model_validator
from backend.config import (
    ADMIN_TOKEN,
    COMPARISON_CHUNKS_PER_DIMENSION,
    COMPARISON_MAX_CHARS_PER_PAPER,
    COMPARISON_MAX_TOTAL_CONTEXT_CHARS,
    CORS_ORIGINS,
    DATA_DIR,
    DEFAULT_CANDIDATE_K,
    MAX_COMPARISON_PAPERS,
    MAX_CONCURRENT_UPLOADS,
    MAX_UPLOAD_MB,
    MAX_UPLOAD_SIZE_BYTES,
    MIN_COMPARISON_PAPERS,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT,
    PROJECT_ROOT,
    RATE_LIMIT_ANSWER,
    RATE_LIMIT_COMPARE,
    RATE_LIMIT_ENABLED,
    RATE_LIMIT_PAPER_COMPARISON,
    RATE_LIMIT_SEARCH,
    RATE_LIMIT_UPLOAD,
    RATE_LIMIT_WINDOW_SECONDS,
    RERANKER_BATCH_SIZE,
    UPLOAD_ROOT as CONFIG_UPLOAD_ROOT,
)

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
    backfill_document_hashes,
    compute_file_sha256,
    find_duplicate_document_groups,
    get_document_by_content_hash,
    register_document,
    get_document,
    list_documents,
    update_document_content_hash,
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
from backend.retrieval_lab_service import (
    BenchmarkQuestionNotFoundError,
    BenchmarkUnavailableError,
    CorpusEmptyError,
    DEFAULT_RERANKER_BATCH_SIZE,
    DEFAULT_TOP_K,
    RetrievalLabService,
)
from backend.paper_comparison_service import (
    ComparisonConflictError,
    ComparisonNotFoundError,
    ComparisonValidationError,
    PaperComparisonError,
    PaperComparisonService,
)


UPLOAD_ROOT = CONFIG_UPLOAD_ROOT
PDF_MAGIC_PREFIX = b"%PDF-"
UPLOAD_CHUNK_SIZE = 64 * 1024

startup_report = {"restored_documents": 0, "skipped_documents": 0}
startup_corrupt_documents = []

index_lock = threading.RLock()
_upload_slots_lock = threading.Lock()
_active_uploads = 0


def _try_acquire_upload_slot() -> bool:
    global _active_uploads
    with _upload_slots_lock:
        if _active_uploads >= MAX_CONCURRENT_UPLOADS:
            return False
        _active_uploads += 1
        return True


def _release_upload_slot() -> None:
    global _active_uploads
    with _upload_slots_lock:
        if _active_uploads > 0:
            _active_uploads -= 1


class SlidingWindowRateLimiter:
    """Lightweight in-memory sliding-window rate limiter keyed by bucket & client IP."""

    def __init__(self, *, enabled: bool = True, window_seconds: int = 60) -> None:
        self.enabled = enabled
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._hits: dict[tuple[str, str], deque[float]] = {}
        self._last_sweep = time.monotonic()

    def check(self, bucket: str, client_key: str, limit: int) -> tuple[bool, int]:
        if not self.enabled or limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - self.window_seconds
        key = (bucket, client_key)
        with self._lock:
            if now - self._last_sweep >= self.window_seconds:
                stale_keys = [
                    k for k, dq in self._hits.items() if not dq or dq[-1] <= cutoff
                ]
                for stale in stale_keys:
                    del self._hits[stale]
                self._last_sweep = now

            queue = self._hits.get(key)
            if queue is None:
                queue = deque()
                self._hits[key] = queue
            while queue and queue[0] <= cutoff:
                queue.popleft()
            if len(queue) >= limit:
                retry_after = max(1, int(self.window_seconds - (now - queue[0])) + 1)
                return False, retry_after
            queue.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = SlidingWindowRateLimiter(
    enabled=RATE_LIMIT_ENABLED,
    window_seconds=RATE_LIMIT_WINDOW_SECONDS,
)


def _client_key(request: Request | None) -> str:
    if request is None or request.client is None or not request.client.host:
        return "unknown"
    return request.client.host


def enforce_rate_limit(request: Request, bucket: str, limit: int) -> None:
    allowed, retry_after = rate_limiter.check(bucket, _client_key(request), limit)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )


def verify_admin_token(request: Request) -> None:
    """Require configured RIA_ADMIN_TOKEN via X-Admin-Token or Bearer header."""
    if not ADMIN_TOKEN:
        return
    provided = request.headers.get("X-Admin-Token", "").strip()
    if not provided:
        auth = request.headers.get("Authorization", "").strip()
        if auth.lower().startswith("bearer "):
            provided = auth[7:].strip()
    if not provided or not hmac.compare_digest(provided, ADMIN_TOKEN):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing admin token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def vector_store_is_empty() -> bool:
    is_empty = getattr(vector_store, "is_empty", None)
    if callable(is_empty):
        return is_empty()
    return not vector_store.chunks


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    try:
        backfill = backfill_document_hashes(UPLOAD_ROOT, DATABASE_PATH)
        if backfill["updated"]:
            logger.info(
                "Backfilled SHA-256 content hashes for %d existing documents.",
                backfill["updated"],
            )
        if backfill["duplicate_groups"]:
            logger.info(
                "Detected %d existing duplicate PDF content group(s) (preserved intact).",
                len(backfill["duplicate_groups"]),
            )
    except Exception:
        logger.exception("Could not backfill SHA-256 hashes for existing documents.")
    report = restoration_service.restore()
    app.state.startup_report = report
    app.state.startup_corrupt_documents = list(
        getattr(restoration_service, "last_skipped_documents", [])
    )
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Admin-Token"],
)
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

llm_client = OllamaClient(
    base_url=OLLAMA_BASE_URL,
    model=OLLAMA_MODEL,
    timeout=OLLAMA_TIMEOUT,
)
answer_service = AnswerService(llm_client=llm_client)
restoration_service = RestorationService(
    vector_store,
    retrieval_service,
    db_path=DATABASE_PATH,
    list_documents=list_documents,
    get_chunks_for_document=get_chunks_for_document,
    embedding_root=DEFAULT_EMBEDDING_ROOT,
)
retrieval_lab_service = RetrievalLabService(
    live_retrieval_service_getter=lambda: retrieval_service,
    live_vector_store_getter=lambda: vector_store,
    live_lock=index_lock,
    embedding_function=generate_embeddings,
    data_dir=DATA_DIR,
)
def resolve_document_content_hash(document) -> str | None:
    """Return stored SHA-256 or lazily compute it from the stored PDF file."""
    existing = document.get("content_hash") if isinstance(document, dict) else None
    if isinstance(existing, str) and existing.strip():
        return existing.strip().lower()
    if not isinstance(document, dict):
        return None
    try:
        stored_filename = validate_stored_filename(document.get("stored_filename"))
        upload_root = UPLOAD_ROOT.resolve()
        file_path = (UPLOAD_ROOT / stored_filename).resolve()
        if file_path.parent != upload_root or not file_path.is_file():
            return None
        digest = compute_file_sha256(file_path)
        if document.get("document_id"):
            try:
                update_document_content_hash(
                    document["document_id"],
                    digest,
                    db_path=DATABASE_PATH,
                )
            except Exception:
                logger.warning(
                    "Could not persist lazily computed hash for %s",
                    document.get("document_id"),
                )
        return digest
    except (OSError, ValueError):
        return None


paper_comparison_service = PaperComparisonService(
    get_document=lambda doc_id: get_document(doc_id),
    get_chunks_for_document=lambda doc_id: get_chunks_for_document(doc_id),
    vector_store_getter=lambda: vector_store,
    embedding_function=generate_embeddings,
    llm_client_getter=lambda: llm_client,
    reranker_getter=lambda: getattr(retrieval_service, "reranker", None),
    index_lock=index_lock,
    resolve_content_hash=resolve_document_content_hash,
    min_papers=MIN_COMPARISON_PAPERS,
    max_papers=MAX_COMPARISON_PAPERS,
    max_chars_per_paper=COMPARISON_MAX_CHARS_PER_PAPER,
    max_total_context_chars=COMPARISON_MAX_TOTAL_CONTEXT_CHARS,
    chunks_per_dimension=COMPARISON_CHUNKS_PER_DIMENSION,
)


class PaperComparisonRequest(BaseModel):
    document_ids: list[str]
    research_objective: str | None = None


class RetrievalCompareRequest(BaseModel):
    query: str
    corpus: Literal["live", "benchmark"] = "live"
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20)
    candidate_k: int = Field(default=DEFAULT_CANDIDATE_K, ge=1, le=100)
    reranker_batch_size: int = Field(default=DEFAULT_RERANKER_BATCH_SIZE, ge=1, le=64)

    @field_validator("top_k", "candidate_k", "reranker_batch_size", mode="before")
    @classmethod
    def reject_boolean_ints(cls, value):
        if isinstance(value, bool):
            raise ValueError("Value must be an integer.")
        return value

    @model_validator(mode="after")
    def validate_candidate_pool(self):
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k.")
        return self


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
        "error_message": document["error_message"],
        "content_hash": document.get("content_hash"),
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


def sanitize_pdf_download_filename(filename, fallback_id):
    raw_name = PureWindowsPath(filename or "").name if isinstance(filename, str) else ""
    cleaned = re.sub(r'[\r\n\x00-\x1f\x7f"\\/;:]', "_", raw_name).strip(" .")
    if not cleaned or cleaned in (".", ".."):
        cleaned = f"{fallback_id}.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    ascii_fallback = cleaned.encode("ascii", "ignore").decode("ascii").strip(" .")
    if not ascii_fallback or ascii_fallback in (".", ".."):
        ascii_fallback = f"{fallback_id}.pdf"
    if not ascii_fallback.lower().endswith(".pdf"):
        ascii_fallback = f"{ascii_fallback}.pdf"
    return cleaned, ascii_fallback


def validate_document_id_param(document_id):
    if not isinstance(document_id, str) or not document_id.strip():
        return False
    if document_id in (".", "..") or ".." in document_id:
        return False
    if "/" in document_id or "\\" in document_id or "\x00" in document_id:
        return False
    if PureWindowsPath(document_id).name != document_id:
        return False
    return True


@app.get("/")
def home():
    return {
        "message": "Research Intelligence Assistant is running!"
    }


@app.get("/health")
def health():
    """Lightweight liveness/readiness endpoint without exposing local paths."""

    store_chunks = getattr(vector_store, "chunks", [])
    report = getattr(app.state, "startup_report", {})
    return {
        "status": "ok",
        "restored_documents": report.get("restored_documents", 0),
        "skipped_documents": report.get("skipped_documents", 0),
        "indexed_chunks": len(store_chunks),
        "reranker_available": getattr(retrieval_service, "reranker", None) is not None,
        "ollama_model": OLLAMA_MODEL,
        "admin_auth_enabled": bool(ADMIN_TOKEN),
    }


@app.get("/startup-status")
def startup_status():
    """Report startup restoration health without exposing stored paths."""

    return {
        "restored_documents": getattr(app.state, "startup_report", {}).get(
            "restored_documents", 0
        ),
        "skipped_documents": getattr(app.state, "startup_report", {}).get(
            "skipped_documents", 0
        ),
        "corrupt_documents": getattr(
            app.state, "startup_corrupt_documents", []
        ),
    }


@app.post("/upload-pdf", dependencies=[Depends(verify_admin_token)])
async def upload_pdf(request: Request, file: UploadFile = File(...)):
    enforce_rate_limit(request, "upload", RATE_LIMIT_UPLOAD)

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        await file.close()
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file."
        )

    if not _try_acquire_upload_slot():
        await file.close()
        raise HTTPException(
            status_code=429,
            detail="Another PDF upload is currently in progress. Please retry shortly.",
        )

    document_id = uuid4().hex
    stored_filename = f"{document_id}.pdf"
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    upload_root_resolved = UPLOAD_ROOT.resolve()
    file_path = (UPLOAD_ROOT / stored_filename).resolve()
    if file_path.parent != upload_root_resolved:
        _release_upload_slot()
        await file.close()
        raise HTTPException(
            status_code=400,
            detail="Invalid upload path.",
        )

    registered = False
    try:
        total_bytes = 0
        first_chunk = True
        hasher = hashlib.sha256()
        with file_path.open("wb") as buffer:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                if first_chunk:
                    if not chunk.startswith(PDF_MAGIC_PREFIX):
                        raise HTTPException(
                            status_code=400,
                            detail="Invalid PDF file. File content does not start with a PDF header.",
                        )
                    first_chunk = False
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_SIZE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"PDF exceeds maximum allowed size of {MAX_UPLOAD_MB} MB.",
                    )
                hasher.update(chunk)
                buffer.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=400,
                detail="The uploaded PDF is empty."
            )

        content_hash = hasher.hexdigest()
        safe_display_name = PureWindowsPath(file.filename).name

        # Content-based deduplication: check SHA-256 against completed documents.
        existing = get_document_by_content_hash(
            content_hash,
            status="completed",
            db_path=DATABASE_PATH,
        )
        if existing is not None:
            file_path.unlink(missing_ok=True)
            return {
                "duplicate": True,
                "document_id": existing["document_id"],
                "filename": existing["filename"],
                "uploaded_filename": safe_display_name,
                "content_hash": content_hash,
                "total_pages": existing["total_pages"],
                "total_chunks": existing["total_chunks"],
                "status": "completed",
                "message": (
                    f"Identical PDF already exists in your Knowledge Base as "
                    f"\"{existing['filename']}\"."
                ),
            }

        # Register document once header/size/duplicate validation passes.
        register_document(
            document_id=document_id,
            filename=safe_display_name,
            stored_filename=stored_filename,
            status="processing",
            content_hash=content_hash,
        )
        registered = True

        def process_upload():
            # 1. Extract text
            pages = extract_text(str(file_path))

            # 2. Create chunks
            chunks = chunk_pages(pages, safe_display_name)

            if not chunks:
                raise HTTPException(
                    status_code=400,
                    detail="No readable text found in this PDF.",
                )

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
            with index_lock:
                vector_store.add_chunks(chunks, embeddings)
                retrieval_service.refresh()

            # 5. Update document status
            update_document_status(
                document_id=document_id,
                status="completed",
                total_pages=len(pages),
                total_chunks=len(chunks),
            )
            return len(pages), len(chunks)

        total_pages, total_chunks = await asyncio.to_thread(process_upload)

        return {
            "duplicate": False,
            "document_id": document_id,
            "filename": safe_display_name,
            "content_hash": content_hash,
            "total_pages": total_pages,
            "total_chunks": total_chunks,
            "status": "completed",
            "message": "PDF processed and indexed successfully."
        }

    except HTTPException as error:
        if registered:
            try:
                delete_document_embeddings(document_id)
            except Exception:
                pass
            try:
                delete_chunks(document_id)
            except Exception:
                pass
        try:
            file_path.unlink(missing_ok=True)
        except Exception:
            pass
        if registered:
            try:
                with index_lock:
                    restoration_service.restore()
            except Exception:
                logger.exception("Could not rebuild indexes after upload rejection.")
            update_document_status(
                document_id=document_id,
                status="failed",
                error_message=str(error.detail)
            )
        raise

    except Exception as error:
        if registered:
            try:
                delete_document_embeddings(document_id)
            except Exception:
                pass
            try:
                delete_chunks(document_id)
            except Exception:
                pass
        try:
            file_path.unlink(missing_ok=True)
        except Exception:
            pass
        if registered:
            try:
                with index_lock:
                    restoration_service.restore()
            except Exception:
                logger.exception("Could not rebuild indexes after upload failure.")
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
        _release_upload_slot()
        await file.close()


@app.get("/documents")
def get_all_documents():

    documents = list_documents()

    return {
        "total_documents": len(documents),
        "documents": [
            public_document(document)
            for document in documents
        ],
        "duplicate_groups": find_duplicate_document_groups(db_path=DATABASE_PATH),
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


@app.get("/documents/{document_id}/file")
def get_document_file(document_id: str, download: bool = False):
    """Stream the original stored PDF file for inline preview or download."""

    if not validate_document_id_param(document_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid document identifier.",
        )

    document = get_document(document_id)
    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    try:
        stored_filename = validate_stored_filename(document["stored_filename"])
    except (KeyError, ValueError):
        logger.error("Invalid stored_filename for document %s", document_id)
        raise HTTPException(
            status_code=404,
            detail="Document file not found.",
        )

    try:
        upload_root = UPLOAD_ROOT.resolve()
        file_path = (UPLOAD_ROOT / stored_filename).resolve()
    except OSError:
        logger.exception("Failed to resolve storage path for document %s", document_id)
        raise HTTPException(
            status_code=404,
            detail="Document file not found.",
        )

    if file_path.parent != upload_root or not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Document file not found.",
        )

    safe_name, ascii_fallback = sanitize_pdf_download_filename(
        document.get("filename"),
        document_id,
    )
    disposition = "attachment" if download else "inline"
    encoded_name = quote(safe_name, safe="")

    return FileResponse(
        path=file_path,
        media_type="application/pdf",
        headers={
            "Content-Disposition": (
                f'{disposition}; filename="{ascii_fallback}"; '
                f"filename*=UTF-8''{encoded_name}"
            ),
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )



@app.post("/search")
def search_documents(http_request: Request, request: SearchRequest):
    enforce_rate_limit(http_request, "search", RATE_LIMIT_SEARCH)

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    if vector_store_is_empty():
        raise HTTPException(
            status_code=400,
            detail="Upload a PDF before searching."
        )

    try:
        with index_lock:
            results = retrieval_service.search(
                request.question,
                top_k=request.top_k,
                candidate_k=max(request.top_k * 3, DEFAULT_CANDIDATE_K),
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
def answer_question(http_request: Request, request: AnswerRequest):
    enforce_rate_limit(http_request, "answer", RATE_LIMIT_ANSWER)

    if not isinstance(request.question, str) or not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    if vector_store_is_empty():
        raise HTTPException(
            status_code=400,
            detail="Upload a PDF before searching."
        )

    try:
        with index_lock:
            if getattr(retrieval_service, "reranker", None) is not None:
                retrieved_results = retrieval_service.reranked_search(
                    request.question,
                    top_k=request.top_k,
                    candidate_k=max(request.top_k * 3, DEFAULT_CANDIDATE_K),
                    reranker_batch_size=RERANKER_BATCH_SIZE,
                )
            else:
                retrieved_results = retrieval_service.search(
                    request.question,
                    top_k=request.top_k,
                    candidate_k=max(request.top_k * 3, DEFAULT_CANDIDATE_K),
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


@app.delete("/documents/{document_id}", dependencies=[Depends(verify_admin_token)])
def delete_document_endpoint(document_id: str):
    logger.info("DELETE request received for document_id=%s", document_id)

    with index_lock:
        document = get_document(document_id)

        if document is None:
            logger.info(
                "DELETE lookup result for document_id=%s: found=False",
                document_id,
            )
            raise HTTPException(status_code=404, detail="Document not found.")

        logger.info(
            "DELETE lookup result for document_id=%s: found=True status=%s",
            document_id,
            document.get("status"),
        )

        if document.get("status") == "processing":
            raise HTTPException(
                status_code=409,
                detail="Document is currently processing.",
            )

        try:
            stored_filename = validate_stored_filename(
                document["stored_filename"]
            )
        except (KeyError, ValueError):
            logger.error("Invalid stored_filename for document %s", document_id)
            raise HTTPException(
                status_code=400,
                detail="Invalid stored filename.",
            )

        upload_path = (UPLOAD_ROOT / stored_filename).resolve()

        try:
            upload_root = UPLOAD_ROOT.resolve()
            if upload_path.parent != upload_root:
                raise ValueError("Unsafe upload path.")
        except (OSError, ValueError):
            raise HTTPException(
                status_code=400,
                detail="Invalid stored filename.",
            )

        if not upload_path.is_file():
            raise HTTPException(
                status_code=500,
                detail="Document cleanup failed.",
            )

        # Step 1: Delete the database record and its chunks.
        try:
            deleted = delete_document(document_id)
        except Exception as error:
            logger.exception("Database deletion failed for %s", document_id)
            raise HTTPException(
                status_code=500,
                detail="Document cleanup failed.",
            ) from error

        if not deleted:
            logger.info(
                "DELETE database record already absent for document_id=%s",
                document_id,
            )
            raise HTTPException(status_code=404, detail="Document not found.")

        logger.info(
            "DELETE database record removed for document_id=%s",
            document_id,
        )

        # Step 2: Rebuild indexes from remaining documents.
        try:
            remaining_completed = [
                item
                for item in list_documents()
                if item.get("status") == "completed"
            ]

            restoration_result = restoration_service.restore()

            if (
                not isinstance(restoration_result, dict)
                or restoration_result.get("skipped_documents", 0) != 0
                or restoration_result.get("restored_documents", 0)
                != len(remaining_completed)
            ):
                raise RuntimeError("Index restoration was incomplete.")

        except Exception as error:
            logger.exception(
                "Index restoration failed after deleting %s",
                document_id,
            )
            raise HTTPException(
                status_code=500,
                detail="Document deleted from database, but index restoration failed. Source files have been preserved.",
            ) from error

        logger.info(
            "DELETE index restoration completed for document_id=%s: restored_documents=%d skipped_documents=%d",
            document_id,
            restoration_result.get("restored_documents", 0),
            restoration_result.get("skipped_documents", 0),
        )

        # Step 3: Remove files only after successful restoration.
        try:
            embeddings_deleted = delete_document_embeddings(document_id)
            upload_path.unlink()
        except Exception as error:
            logger.exception("File cleanup failed for %s", document_id)
            raise HTTPException(
                status_code=500,
                detail="Document deleted, but file cleanup failed.",
            ) from error

        logger.info(
            "DELETE file cleanup completed for document_id=%s: embeddings_deleted=%s pdf_deleted=True",
            document_id,
            embeddings_deleted,
        )

        logger.info(
            "DELETE completed successfully for document_id=%s",
            document_id,
        )

        return {
            "document_id": document_id,
            "status": "deleted",
        }


@app.get("/retrieval-lab/status")
def retrieval_lab_status():
    """Return Retrieval Lab readiness for live, benchmark, and reranker state."""

    return retrieval_lab_service.get_status()


@app.post("/retrieval-lab/compare")
def retrieval_lab_compare(http_request: Request, request: RetrievalCompareRequest):
    """Compare BM25, Semantic, Hybrid RRF, and Cross-Encoder on one query."""
    enforce_rate_limit(http_request, "compare", RATE_LIMIT_COMPARE)

    if not request.query.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter a query.",
        )

    try:
        return retrieval_lab_service.compare(
            request.query,
            corpus=request.corpus,
            top_k=request.top_k,
            candidate_k=request.candidate_k,
            reranker_batch_size=request.reranker_batch_size,
        )
    except CorpusEmptyError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except BenchmarkUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception:
        logger.exception("Retrieval Lab comparison failed")
        raise HTTPException(
            status_code=500,
            detail="Retrieval comparison failed.",
        )


@app.get("/retrieval-lab/benchmarks")
def retrieval_lab_benchmarks():
    """Return precomputed benchmark macro metrics across retrieval methods."""

    try:
        return retrieval_lab_service.get_benchmark_summary()
    except BenchmarkUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error))
    except Exception:
        logger.exception("Could not load benchmark summary")
        raise HTTPException(
            status_code=500,
            detail="Could not load benchmark summary.",
        )


@app.get("/retrieval-lab/benchmarks/{question_id}")
def retrieval_lab_benchmark_question(question_id: str):
    """Return precomputed per-question comparison across retrieval methods."""

    try:
        return retrieval_lab_service.get_benchmark_question_comparison(question_id)
    except BenchmarkQuestionNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))
    except BenchmarkUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error))
    except Exception:
        logger.exception("Could not load benchmark question %s", question_id)
        raise HTTPException(
            status_code=500,
            detail="Could not load benchmark question comparison.",
        )


@app.get("/paper-comparison/config")
def paper_comparison_config():
    """Return configured limits for multi-paper research comparison."""

    cfg = paper_comparison_service.get_config()
    return {
        "min_papers": cfg["min_papers"],
        "max_papers": cfg["max_papers"],
        "ollama_model": OLLAMA_MODEL,
        "max_upload_mb": MAX_UPLOAD_MB,
    }


@app.post("/paper-comparison/compare")
def compare_research_papers(http_request: Request, request: PaperComparisonRequest):
    """Generate a grounded multi-paper research comparison with page citations."""
    enforce_rate_limit(http_request, "paper_comparison", RATE_LIMIT_PAPER_COMPARISON)

    try:
        return paper_comparison_service.compare_papers(
            request.document_ids,
            research_objective=request.research_objective,
        )
    except ComparisonValidationError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except ComparisonNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))
    except ComparisonConflictError as error:
        raise HTTPException(status_code=409, detail=str(error))
    except OllamaUnavailableError:
        logger.exception("Ollama unavailable during paper comparison")
        raise HTTPException(status_code=503, detail="Ollama is unavailable.")
    except OllamaTimeoutError:
        logger.exception("Ollama timed out during paper comparison")
        raise HTTPException(status_code=504, detail="Ollama request timed out.")
    except (OllamaHTTPError, OllamaResponseError, OllamaClientError):
        logger.exception("Ollama generation failed during paper comparison")
        raise HTTPException(status_code=502, detail="Ollama generation failed.")
    except PaperComparisonError as error:
        logger.exception("Paper comparison failed")
        raise HTTPException(status_code=500, detail=str(error))
    except Exception:
        logger.exception("Unexpected error during paper comparison")
        raise HTTPException(
            status_code=500,
            detail="Research paper comparison failed.",
        )
