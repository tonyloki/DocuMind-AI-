"""Tests for PDF extraction, metadata preservation, and upload validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from loaders.pdf_loader import PDFLoader, sanitize_filename, validate_pdf_bytes


def test_load_pdf_preserves_metadata_and_1_indexed_pages(sample_pdfs: list[Path]) -> None:
    target = sample_pdfs[0]
    docs = PDFLoader.load_pdf(target)
    assert len(docs) == 2
    assert docs[0].metadata["source"] == target.name
    assert docs[0].metadata["page"] == 1
    assert docs[1].metadata["page"] == 2
    assert docs[0].metadata["total_pages"] == 2
    assert len(docs[0].metadata["doc_hash"]) == 64
    assert docs[0].metadata["doc_id"] == docs[0].metadata["doc_hash"][:16]
    assert docs[0].metadata["file_type"] == "pdf"


def test_load_from_bytes_and_cleanup(sample_pdfs: list[Path], tmp_path: Path) -> None:
    pdf = sample_pdfs[1]
    raw = pdf.read_bytes()
    staging = tmp_path / "staging"
    docs = PDFLoader.load_from_bytes(f"../unsafe/{pdf.name}", raw, staging)
    assert len(docs) == 2
    assert docs[0].metadata["source"] == pdf.name
    assert list(staging.iterdir()) == []


def test_validation_rejects_invalid_uploads() -> None:
    with pytest.raises(ValueError, match="Only PDF"):
        validate_pdf_bytes("notes.txt", b"%PDF-1.4 fake")

    with pytest.raises(ValueError, match="empty"):
        validate_pdf_bytes("empty.pdf", b"")

    with pytest.raises(ValueError, match="valid PDF"):
        validate_pdf_bytes("spoofed.pdf", b"not actually a pdf file")

    with pytest.raises(ValueError, match="maximum allowed size"):
        validate_pdf_bytes("huge.pdf", b"%PDF-1.4" + b"0" * (2 * 1024 * 1024), max_size_mb=1)

    assert sanitize_filename("../../etc/secret.pdf") == "secret.pdf"
