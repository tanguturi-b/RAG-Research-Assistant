
import hashlib
from pathlib import Path, PureWindowsPath

from datetime import datetime, timezone

from backend.database import (
    DATABASE_PATH,
    get_connection,
    initialize_database
)


def compute_file_sha256(file_path, chunk_size: int = 65536) -> str:
    """Stream a file in fixed-size chunks and return its lowercase SHA-256 hex digest."""
    hasher = hashlib.sha256()
    with Path(file_path).open("rb") as source:
        while True:
            chunk = source.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _normalize_content_hash(content_hash):
    if content_hash is None:
        return None
    if not isinstance(content_hash, str):
        raise ValueError("content_hash must be a string or None.")
    normalized = content_hash.strip().lower()
    return normalized or None


def register_document(
    document_id,
    filename,
    stored_filename,
    status="processing",
    db_path=DATABASE_PATH,
    content_hash=None,
):
    """Register a newly uploaded document."""

    uploaded_at = datetime.now(timezone.utc).isoformat()
    normalized_hash = _normalize_content_hash(content_hash)

    with get_connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO documents (
                document_id,
                filename,
                stored_filename,
                status,
                uploaded_at,
                content_hash
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                filename,
                stored_filename,
                status,
                uploaded_at,
                normalized_hash,
            )
        )

    return get_document(document_id, db_path)


def get_document_by_content_hash(
    content_hash,
    *,
    status="completed",
    db_path=DATABASE_PATH,
):
    """Return the earliest matching document for a SHA-256 content hash, if any."""
    normalized_hash = _normalize_content_hash(content_hash)
    if not normalized_hash:
        return None

    with get_connection(db_path) as connection:
        if status is None:
            row = connection.execute(
                """
                SELECT *
                FROM documents
                WHERE content_hash = ?
                ORDER BY uploaded_at ASC, document_id ASC
                LIMIT 1
                """,
                (normalized_hash,),
            ).fetchone()
        else:
            row = connection.execute(
                """
                SELECT *
                FROM documents
                WHERE content_hash = ? AND status = ?
                ORDER BY uploaded_at ASC, document_id ASC
                LIMIT 1
                """,
                (normalized_hash, status),
            ).fetchone()

    return dict(row) if row else None


def update_document_content_hash(
    document_id,
    content_hash,
    db_path=DATABASE_PATH,
):
    """Store or update a document's SHA-256 content hash."""
    normalized_hash = _normalize_content_hash(content_hash)
    if not normalized_hash:
        raise ValueError("content_hash must be a non-empty string.")

    with get_connection(db_path) as connection:
        cursor = connection.execute(
            """
            UPDATE documents
            SET content_hash = ?
            WHERE document_id = ?
            """,
            (normalized_hash, document_id),
        )
    return cursor.rowcount == 1


def find_duplicate_document_groups(db_path=DATABASE_PATH):
    """Read-only report of groups sharing identical non-empty SHA-256 hashes."""
    with get_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT document_id, filename, status, uploaded_at, content_hash
            FROM documents
            WHERE content_hash IS NOT NULL AND TRIM(content_hash) != ''
            ORDER BY uploaded_at ASC, document_id ASC
            """
        ).fetchall()

    grouped = {}
    for row in rows:
        digest = row["content_hash"].strip().lower()
        grouped.setdefault(digest, []).append(dict(row))

    return [
        {
            "content_hash": digest,
            "count": len(items),
            "document_ids": [item["document_id"] for item in items],
            "filenames": [item["filename"] for item in items],
        }
        for digest, items in grouped.items()
        if len(items) > 1
    ]


def backfill_document_hashes(upload_root, db_path=DATABASE_PATH):
    """Non-destructively backfill SHA-256 hashes for existing documents missing them."""
    root = Path(upload_root).resolve()
    documents = list_documents(db_path)
    updated = 0
    skipped_missing = 0
    already_present = 0

    for doc in documents:
        if doc.get("content_hash"):
            already_present += 1
            continue
        stored_filename = doc.get("stored_filename")
        if (
            not isinstance(stored_filename, str)
            or not stored_filename
            or "/" in stored_filename
            or "\\" in stored_filename
            or PureWindowsPath(stored_filename).name != stored_filename
        ):
            skipped_missing += 1
            continue
        file_path = (root / stored_filename).resolve()
        if file_path.parent != root or not file_path.is_file():
            skipped_missing += 1
            continue
        digest = compute_file_sha256(file_path)
        if update_document_content_hash(doc["document_id"], digest, db_path=db_path):
            updated += 1

    return {
        "updated": updated,
        "already_present": already_present,
        "skipped_missing": skipped_missing,
        "duplicate_groups": find_duplicate_document_groups(db_path=db_path),
    }


def get_document(document_id, db_path=DATABASE_PATH):
    """Retrieve one document using its ID."""

    with get_connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT *
            FROM documents
            WHERE document_id = ?
            """,
            (document_id,)
        ).fetchone()

    return dict(row) if row else None


def list_documents(db_path=DATABASE_PATH):
    """Retrieve all registered documents."""

    with get_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM documents
            ORDER BY uploaded_at DESC, document_id ASC
            """
        ).fetchall()

    return [dict(row) for row in rows]


def update_document_status(
    document_id,
    status,
    total_pages=0,
    total_chunks=0,
    error_message=None,
    db_path=DATABASE_PATH
):
    """Update document processing information."""

    with get_connection(db_path) as connection:
        cursor = connection.execute(
            """
            UPDATE documents
            SET status = ?,
                total_pages = ?,
                total_chunks = ?,
                error_message = ?
            WHERE document_id = ?
            """,
            (
                status,
                total_pages,
                total_chunks,
                error_message,
                document_id
            )
        )

    return cursor.rowcount == 1


def delete_document(document_id, db_path=DATABASE_PATH):
    """Delete a document record."""

    with get_connection(db_path) as connection:
        cursor = connection.execute(
            """
            DELETE FROM documents
            WHERE document_id = ?
            """,
            (document_id,)
        )

    return cursor.rowcount == 1


def _stable_chunk_id(document_id, page_number, chunk_index):
    identity = f"{document_id}:{page_number}:{chunk_index}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def save_chunks(document_id, chunks, db_path=DATABASE_PATH):
    """Save a document's chunks atomically."""

    rows = []
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise TypeError("Each chunk must be a dictionary.")

        missing = [
            field
            for field in (
                "document_name",
                "page_number",
                "chunk_index",
                "text",
            )
            if field not in chunk
        ]
        if missing:
            raise ValueError(
                "Chunk is missing required fields: " + ", ".join(missing)
            )

        page_number = chunk["page_number"]
        chunk_index = chunk["chunk_index"]
        text = chunk["text"]
        if isinstance(page_number, bool) or not isinstance(page_number, int):
            raise TypeError("page_number must be an integer.")
        if isinstance(chunk_index, bool) or not isinstance(chunk_index, int):
            raise TypeError("chunk_index must be an integer.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string.")

        chunk_id = chunk.get("chunk_id")
        if chunk_id is None:
            chunk_id = _stable_chunk_id(document_id, page_number, chunk_index)
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError("chunk_id must be a non-empty string.")

        rows.append(
            (
                chunk_id,
                document_id,
                chunk["document_name"],
                page_number,
                chunk_index,
                text,
            )
        )

    with get_connection(db_path) as connection:
        connection.executemany(
            """
            INSERT INTO chunks (
                chunk_id,
                document_id,
                document_name,
                page_number,
                chunk_index,
                text
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def get_chunks(db_path=DATABASE_PATH):
    """Retrieve all chunks ordered by document and chunk position."""

    with get_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT
                chunk_id,
                document_id,
                document_name,
                page_number,
                chunk_index,
                text
            FROM chunks
            ORDER BY document_id, page_number, chunk_index
            """
        ).fetchall()

    return [dict(row) for row in rows]


def get_chunks_for_document(document_id, db_path=DATABASE_PATH):
    """Retrieve chunks for one document ordered by position."""

    with get_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT
                chunk_id,
                document_id,
                document_name,
                page_number,
                chunk_index,
                text
            FROM chunks
            WHERE document_id = ?
            ORDER BY page_number, chunk_index
            """,
            (document_id,),
        ).fetchall()

    return [dict(row) for row in rows]


def delete_chunks(document_id, db_path=DATABASE_PATH):
    """Delete all chunks for one document."""

    with get_connection(db_path) as connection:
        cursor = connection.execute(
            "DELETE FROM chunks WHERE document_id = ?",
            (document_id,),
        )

    return cursor.rowcount
