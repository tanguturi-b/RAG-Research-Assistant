
from backend.database import (
    get_connection,
    initialize_database,
    DATABASE_PATH
)


def test_database_initialization():
    initialize_database()

    assert DATABASE_PATH.exists()


def test_documents_table_exists():
    initialize_database()

    with get_connection() as connection:

        result = connection.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            AND name = 'documents'
        """).fetchone()

    assert result is not None
    assert result["name"] == "documents"


def test_chunks_table_exists():
    initialize_database()

    with get_connection() as connection:
        result = connection.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            AND name = 'chunks'
        """).fetchone()

    assert result is not None
    assert result["name"] == "chunks"
