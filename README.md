# Research Intelligence Assistant Backend

The backend is a FastAPI application for PDF ingestion, persistent chunk/embedding
storage, semantic/BM25/hybrid retrieval, ONNX cross-encoder reranking, and local
Ollama answer generation.

## Dependencies

- `requirements.txt` — minimal production dependencies (`fastapi`, `uvicorn`,
  `pydantic`, `python-multipart`, `pypdf`, `numpy`, `onnxruntime`, `tokenizers`)
- `requirements-dev.txt` — adds `pytest`, `httpx2`, and `psutil` for testing and
  RAM measurements

## Models

Verify or download local ONNX models (no extra dependencies required):

```powershell
.\venv\Scripts\python.exe -m backend.download_models --check
.\venv\Scripts\python.exe -m backend.download_models
```

## Run

Low-memory single-worker server (recommended):

```powershell
.\venv\Scripts\python.exe -m backend.run_server
```

Or explicitly via Uvicorn (always use `--workers 1` on constrained RAM):

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

## API

- `GET /health` - lightweight liveness/readiness check
- `GET /startup-status` - startup restoration counts and skipped/corrupt documents
- `POST /upload-pdf` - upload and index a PDF (15 MB max, `%PDF-` header check, concurrency limit 1, optional admin token)
- `GET /documents` - list documents
- `GET /documents/{document_id}` - document details
- `GET /documents/{document_id}/file` - stream PDF preview (`inline`) or download (`?download=true`)
- `POST /search` - hybrid search
- `POST /answer` - retrieve, optionally rerank, and generate a cited answer via local Ollama
- `DELETE /documents/{document_id}` - delete a document and rebuild indexes (optional admin token)
- `GET /retrieval-lab/status` - Retrieval Lab readiness
- `POST /retrieval-lab/compare` - compare BM25, Semantic, Hybrid RRF, and Cross-Encoder
- `GET /retrieval-lab/benchmarks` - precomputed benchmark macro metrics
- `GET /retrieval-lab/benchmarks/{question_id}` - per-question benchmark comparison
- `GET /paper-comparison/config` - configured min/max papers for multi-paper research comparison
- `POST /paper-comparison/compare` - grounded multi-paper comparison with page-level citations and optional research objective assessment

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
- `RIA_EMBEDDING_MODEL_REPO` - HuggingFace repo for embedding model download
- `RIA_RERANKER_MODEL_REPO` - HuggingFace repo for reranker model download
- `RIA_OLLAMA_BASE_URL` - Ollama base URL
- `RIA_OLLAMA_MODEL` - Ollama chat model (default: `qwen2.5:3b`)
- `RIA_OLLAMA_TIMEOUT` - Ollama request timeout in seconds (default: `120`)
- `RIA_ONNX_INTRA_OP_THREADS` - ONNX intra-op thread count (default: `1`)
- `RIA_ONNX_INTER_OP_THREADS` - ONNX inter-op thread count (default: `1`)
- `RIA_ONNX_ENABLE_MEM_ARENA` - ONNX CPU memory arena (default: `false`)
- `RIA_ONNX_ENABLE_MEM_PATTERN` - ONNX memory pattern optimization (default: `false`)
- `RIA_EMBEDDING_BATCH_SIZE` - embedding inference batch size (default: `4`)
- `RIA_RERANKER_BATCH_SIZE` - cross-encoder reranker batch size (default: `1`)
- `RIA_DEFAULT_CANDIDATE_K` - default hybrid candidate pool size (default: `20`)
- `RIA_MAX_UPLOAD_MB` - max PDF upload size in MB (default: `15`)
- `RIA_MAX_CONCURRENT_UPLOADS` - max concurrent uploads (default: `1`)
- `RIA_CORS_ORIGINS` - comma-separated allowed CORS origins (default: `http://localhost:5173,http://127.0.0.1:5173`)
- `RIA_ADMIN_TOKEN` - optional token required via `X-Admin-Token` or `Authorization: Bearer` for upload/delete (disabled when empty)
- `RIA_RATE_LIMIT_ENABLED` - enable sliding-window rate limits (default: `true`)
- `RIA_RATE_LIMIT_WINDOW_SECONDS` - rate-limit window in seconds (default: `60`)
- `RIA_RATE_LIMIT_UPLOAD` / `RIA_RATE_LIMIT_ANSWER` / `RIA_RATE_LIMIT_SEARCH` / `RIA_RATE_LIMIT_COMPARE` - per-window limits (`10` / `30` / `60` / `30`)
- `RIA_MAX_COMPARISON_PAPERS` - max papers per Research Paper Comparison session (default: `5`, min: `2`)
- `RIA_COMPARISON_MAX_CHARS_PER_PAPER` - max evidence characters sampled per paper (default: `4500`)
- `RIA_COMPARISON_MAX_TOTAL_CONTEXT_CHARS` - max total evidence characters across papers (default: `18000`)
- `RIA_COMPARISON_CHUNKS_PER_DIMENSION` - max retrieved chunks per aspect probe (default: `2`)
- `RIA_RATE_LIMIT_PAPER_COMPARISON` - per-window rate limit for `/paper-comparison/compare` (default: `15`)

Defaults point to repository `data/`, `models/`, and `data/research.db`.

## Tests

Run the complete backend suite from the repository root:

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

## Frontend Setup

From the repository root:

1. Navigate to the frontend directory:
   ```powershell
   cd frontend
   ```
2. Install dependencies:
   ```powershell
   npm install
   ```
3. Start the development server:
   ```powershell
   npm run dev
   ```
4. Build for production:
   ```powershell
   npm run build
   ```

The Vite development server runs on port `5173`, and requests to `/api` are proxied to `http://127.0.0.1:8000` (configured in `frontend/vite.config.js`).

## Known limitations

- Scanned/image-only PDFs are not OCR'd; text extraction depends on PDF text layers.
- Citation validation confirms citation syntax and source-registry membership. It
  does not verify claim-level support in a passage.
- Startup restoration skips invalid completed documents and reports them through
  `/startup-status` and logs.
- Deletion and upload are designed for recovery, but failures across SQLite,
  filesystem, and in-memory indexes can still require reconciliation/inspection;
  partial-failure API responses identify where the operation stopped.
- Rate limiting is in-memory per process (appropriate for single-worker deployment).
