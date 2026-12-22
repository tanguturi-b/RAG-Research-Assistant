
import sqlite3
from contextlib import contextmanager
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

DATABASE_PATH = BASE_DIR / "data" / "research.db"


@contextmanager
def get_connection(db_path=DATABASE_PATH):
    """Open a SQLite connection and close it safely."""

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row

    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database(db_path=DATABASE_PATH):
    """Create the documents table if it does not exist."""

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
                error_message TEXT
            )
        """)
