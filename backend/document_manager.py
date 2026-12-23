
import hashlib

from datetime import datetime, timezone

from backend.database import (
    DATABASE_PATH,
    get_connection,
    initialize_database
)


def register_document(
    document_id,
    filename,
    stored_filename,
    status="processing",
    db_path=DATABASE_PATH
):
    """Register a newly uploaded document."""

    uploaded_at = datetime.now(timezone.utc).isoformat()

    with get_connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO documents (
                document_id,
                filename,
                stored_filename,
                status,
                uploaded_at
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                document_id,
                filename,
                stored_filename,
                status,
                uploaded_at
            )
        )

    return get_document(document_id, db_path)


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
