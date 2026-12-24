import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_from_directory(directory: Path, code: str) -> str:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(PROJECT_ROOT)
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=directory,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def test_embedding_model_load_is_independent_of_current_directory(tmp_path):
    output = run_from_directory(
        tmp_path,
        "from backend.embeddings import session, tokenizer; "
        "print(session is not None and tokenizer is not None)",
    )

    assert output == "True"


def test_configured_paths_are_absolute(tmp_path):
    environment = os.environ.copy()
    environment["RIA_DATA_DIR"] = str(tmp_path / "configured-data")
    environment["PYTHONPATH"] = str(PROJECT_ROOT)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "from backend.config import DATA_DIR, UPLOAD_ROOT, EMBEDDING_ROOT, "
            "DATABASE_PATH; print(';'.join(str(path) for path in "
            "(DATA_DIR, UPLOAD_ROOT, EMBEDDING_ROOT, DATABASE_PATH)))",
        ],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )

    paths = [Path(value) for value in completed.stdout.strip().split(";")]
    assert all(path.is_absolute() for path in paths)
    assert paths[0] == (tmp_path / "configured-data").resolve()
    assert paths[1] == (tmp_path / "configured-data" / "uploads").resolve()
