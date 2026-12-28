
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from backend.config import DATABASE_PATH as CONFIG_DATABASE_PATH

BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_PATH = CONFIG_DATABASE_PATH


@contextmanager
def get_connection(db_path=DATABASE_PATH):
    """Open a SQLite connection and close it safely."""

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.row_factory = sqlite3.Row

    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database(db_path=DATABASE_PATH):
    """Create the documents and chunks tables if they do not exist."""

    with get_connection(db_path) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL UNIQUE,
                total_pages INTEGER DEFAULT 0,
                total_chunks INTEGER DEFAULT 0,
                status TEXT NOT NULL,
                uploaded_at TEXT NOT NULL,
                error_message TEXT,
                content_hash TEXT
            )
        """)
        # Safe, additive migration for existing databases created before content_hash.
        existing_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(documents)").fetchall()
        }
        if "content_hash" not in existing_columns:
            connection.execute("ALTER TABLE documents ADD COLUMN content_hash TEXT")
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_documents_content_hash
            ON documents(content_hash)
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                document_name TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                FOREIGN KEY (document_id)
                    REFERENCES documents(document_id)
                    ON DELETE CASCADE,
                UNIQUE (document_id, page_number, chunk_index)
            )
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_document_id
            ON chunks(document_id)
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_document_page_chunk
            ON chunks(document_id, page_number, chunk_index)
        """)
