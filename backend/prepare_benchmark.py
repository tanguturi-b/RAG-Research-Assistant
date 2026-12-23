"""Prepare the project benchmark PDFs for retrieval evaluation.

This script reads PDFs and creates a JSON Lines chunk file only. It does not
initialize or modify any application database or search index.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.chunker import chunk_pages  # noqa: E402
from backend.pdf_reader import extract_text  # noqa: E402


BENCHMARK_FOLDER = PROJECT_ROOT / "benchmark_papers"
OUTPUT_FILE = PROJECT_ROOT / "data" / "benchmark_chunks.jsonl"
EXPECTED_PDFS = {
    "dense_passage_retrieval.pdf",
    "rag_original.pdf",
    "self_rag.pdf",
}


class BenchmarkPreparationError(RuntimeError):
    """Raised when benchmark preparation cannot be completed safely."""


def document_id(filename: str) -> str:
    """Return a stable identifier derived from an exact PDF filename."""

    return hashlib.sha256(filename.encode("utf-8")).hexdigest()


def prepare_benchmark() -> list[dict[str, Any]]:
    """Extract and chunk benchmark PDFs, returning records for JSON Lines output."""

    if not BENCHMARK_FOLDER.exists():
        raise BenchmarkPreparationError(
            f"Benchmark folder is missing: {BENCHMARK_FOLDER}"
        )
    if not BENCHMARK_FOLDER.is_dir():
        raise BenchmarkPreparationError(
            f"Benchmark path is not a folder: {BENCHMARK_FOLDER}"
        )

    pdf_paths = sorted(BENCHMARK_FOLDER.glob("*.pdf"), key=lambda path: path.name)
    if not pdf_paths:
        raise BenchmarkPreparationError(
            f"No PDF files found in benchmark folder: {BENCHMARK_FOLDER}"
        )

    found_names = {path.name for path in pdf_paths}
    missing_names = sorted(EXPECTED_PDFS - found_names)
    if missing_names:
        raise BenchmarkPreparationError(
            "Missing expected PDF(s): " + ", ".join(missing_names)
        )

    all_records: list[dict[str, Any]] = []
    for pdf_path in pdf_paths:
        try:
            pages = extract_text(str(pdf_path))
        except Exception as exc:
            raise BenchmarkPreparationError(
                f"Failed to extract PDF '{pdf_path.name}': {exc}"
            ) from exc

        if not isinstance(pages, list):
            raise BenchmarkPreparationError(
                f"Unexpected extraction result for '{pdf_path.name}': "
                "expected a list of page mappings"
            )

        try:
            chunks = chunk_pages(pages, pdf_path.name)
        except Exception as exc:
            raise BenchmarkPreparationError(
                f"Failed to chunk PDF '{pdf_path.name}': {exc}"
            ) from exc

        if not chunks:
            raise BenchmarkPreparationError(
                f"PDF '{pdf_path.name}' produced no chunks"
            )

        records: list[dict[str, Any]] = []
        for chunk in chunks:
            record = dict(chunk)
            record["document_filename"] = pdf_path.name
            record["document_id"] = document_id(pdf_path.name)
            records.append(record)

        all_records.extend(records)
        print(
            f"{pdf_path.name}: {len(pages)} pages, "
            f"{len(chunks)} chunks"
        )

    validate_records(all_records)
    return all_records


def validate_records(records: list[dict[str, Any]]) -> None:
    """Validate required output fields and processed expected documents."""

    document_names = {
        record.get("document_filename")
        for record in records
        if isinstance(record, dict)
    }
    missing_names = sorted(EXPECTED_PDFS - document_names)
    if missing_names:
        raise BenchmarkPreparationError(
            "Expected PDF(s) were not processed: " + ", ".join(missing_names)
        )

    required_fields = (
        "document_name",
        "document_filename",
        "document_id",
        "page_number",
        "chunk_index",
        "text",
    )
    for line_number, record in enumerate(records, start=1):
        missing_fields = [field for field in required_fields if field not in record]
        if missing_fields:
            raise BenchmarkPreparationError(
                f"Chunk record {line_number} is missing required metadata: "
                + ", ".join(missing_fields)
            )
        if not isinstance(record["text"], str) or not record["text"].strip():
            raise BenchmarkPreparationError(
                f"Chunk record {line_number} contains empty text"
            )
        if not isinstance(record["document_filename"], str) or not record["document_filename"]:
            raise BenchmarkPreparationError(
                f"Chunk record {line_number} has an invalid document filename"
            )
        if not isinstance(record["document_name"], str) or not record["document_name"]:
            raise BenchmarkPreparationError(
                f"Chunk record {line_number} has an invalid document name"
            )
        if record["document_name"] != record["document_filename"]:
            raise BenchmarkPreparationError(
                f"Chunk record {line_number} document_name does not match "
                "document_filename"
            )
        if not isinstance(record["document_id"], str) or not record["document_id"]:
            raise BenchmarkPreparationError(
                f"Chunk record {line_number} has an invalid document identifier"
            )
        if (
            isinstance(record["page_number"], bool)
            or not isinstance(record["page_number"], int)
            or record["page_number"] <= 0
        ):
            raise BenchmarkPreparationError(
                f"Chunk record {line_number} has an invalid page number"
            )
        if (
            isinstance(record["chunk_index"], bool)
            or not isinstance(record["chunk_index"], int)
            or record["chunk_index"] < 0
        ):
            raise BenchmarkPreparationError(
                f"Chunk record {line_number} has an invalid chunk index"
            )


def write_jsonl(records: list[dict[str, Any]]) -> None:
    """Write records as UTF-8 JSON Lines."""

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = OUTPUT_FILE.with_suffix(".jsonl.tmp")
    try:
        with temporary_file.open("w", encoding="utf-8", newline="\n") as output:
            for record in records:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
        temporary_file.replace(OUTPUT_FILE)
    except Exception as exc:
        temporary_file.unlink(missing_ok=True)
        raise BenchmarkPreparationError(
            f"Failed to write output '{OUTPUT_FILE}': {exc}"
        ) from exc


def main() -> int:
    try:
        records = prepare_benchmark()
        write_jsonl(records)
    except BenchmarkPreparationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {len(records)} chunks to {OUTPUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
