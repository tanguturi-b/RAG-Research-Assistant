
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
