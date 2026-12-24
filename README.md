# Research Intelligence Assistant Backend

The backend is a FastAPI application for PDF ingestion, persistent chunk/embedding
storage, semantic/BM25/hybrid retrieval, ONNX cross-encoder reranking, and local
Ollama answer generation.

## Run

From the repository root:

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

The API is also available from other working directories as long as the repository
is on `PYTHONPATH` or the package/application is installed in the active environment.

## API

- `POST /upload-pdf` - upload and index a PDF
- `GET /documents` - list documents
- `GET /documents/{document_id}` - document details
- `POST /search` - hybrid search
- `POST /answer` - retrieve, optionally rerank, and generate a cited answer
- `DELETE /documents/{document_id}` - delete a document and rebuild indexes
- `GET /startup-status` - startup restoration counts and skipped/corrupt documents

Search and answer requests use `question` and `top_k` (1-20). Boolean `top_k` values
are rejected for answer requests. Whitespace-only questions are rejected by endpoint
validation.

## Runtime configuration

Environment variables are:

- `RIA_PROJECT_ROOT` - project root used for default model/data locations
- `RIA_DATA_DIR` - data directory
- `RIA_UPLOAD_DIR` - uploaded PDF directory
- `RIA_EMBEDDING_DIR` - persistent embedding directory
- `RIA_DATABASE_PATH` - SQLite database path
- `RIA_EMBEDDING_MODEL_DIR` - ONNX embedding model directory
- `RIA_RERANKER_MODEL_DIR` - ONNX reranker model directory
- `RIA_OLLAMA_BASE_URL` - Ollama base URL
- `RIA_OLLAMA_MODEL` - Ollama chat model
- `RIA_OLLAMA_TIMEOUT` - Ollama request timeout in seconds

Defaults point to repository `data/`, `models/`, and `data/research.db`.

## Tests

Run the complete backend suite from the repository root:

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

The suite includes unit/component tests plus API and persistence integration tests
for upload, retrieval, restoration, migration, and deletion. Real Ollama and PDF
model execution may require the corresponding local services/files.

## Known limitations

- Scanned/image-only PDFs are not OCR'd; text extraction depends on PDF text layers.
- Citation validation confirms citation syntax and source-registry membership. It
  does not verify claim-level support in a passage.
- Startup restoration skips invalid completed documents and reports them through
  `/startup-status` and logs.
- Deletion and upload are designed for recovery, but failures across SQLite,
  filesystem, and in-memory indexes can still require reconciliation/inspection;
  partial-failure API responses identify where the operation stopped.
