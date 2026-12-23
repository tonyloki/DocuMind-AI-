"""PDF document loader with validation, SHA-256 hashing, and metadata preservation.

Extracts page-level text from PDF documents and attaches normalized 1-indexed
page numbers and document integrity hashes for reliable citations and deduplication.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from config import MAX_UPLOAD_SIZE_MB
from utils.logging_utils import get_logger

logger = get_logger("pdf_loader")


def compute_sha256_bytes(data: bytes) -> str:
    """Compute a deterministic SHA-256 hex digest for raw PDF bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(file_path: str | Path) -> str:
    """Compute a SHA-256 hex digest for a file on disk."""
    h = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def validate_pdf_bytes(file_name: str, data: bytes, max_size_mb: int = MAX_UPLOAD_SIZE_MB) -> None:
    """Validate uploaded PDF filename, magic header, non-emptiness, and size."""
    if not file_name or not file_name.lower().endswith(".pdf"):
        raise ValueError(f"Unsupported file '{file_name}'. Only PDF (.pdf) files are supported.")
    if not data:
        raise ValueError(f"File '{file_name}' is empty.")
    max_bytes = max_size_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise ValueError(
            f"File '{file_name}' exceeds the maximum allowed size of {max_size_mb} MB."
        )
    if not data[:1024].lstrip().startswith(b"%PDF"):
        raise ValueError(f"File '{file_name}' does not appear to be a valid PDF document.")


def sanitize_filename(file_name: str) -> str:
    """Normalize a user-provided filename to avoid path traversal issues."""
    return Path(file_name).name.strip()


class PDFLoader:
    """Extracts page-level text and rich metadata from PDF files."""

    @staticmethod
    def load_pdf(
        pdf_path: str | Path,
        *,
        source_name: str | None = None,
        doc_hash: str | None = None,
    ) -> list[Document]:
        """Load a PDF file into LangChain Documents with normalized 1-indexed page numbers."""
        path = Path(pdf_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Unsupported file extension '{path.suffix}'. Expected .pdf.")

        display_name = sanitize_filename(source_name or path.name)
        file_hash = doc_hash or compute_sha256_file(path)
        ingested_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        try:
            loader = PyPDFLoader(str(path))
            raw_docs = loader.load()
        except Exception as exc:
            logger.exception("Failed to extract text from PDF '%s'", display_name)
            raise ValueError(f"Unable to read PDF '{display_name}': {exc}") from exc

        total_pages = len(raw_docs)
        if total_pages == 0:
            raise ValueError(f"PDF '{display_name}' contains no readable pages.")

        documents: list[Document] = []
        for idx, doc in enumerate(raw_docs):
            text = (doc.page_content or "").strip()
            if not text:
                logger.warning("Skipping blank page %d in '%s'", idx + 1, display_name)
                continue

            raw_page = doc.metadata.get("page", idx)
            try:
                page_number = int(raw_page) + 1
            except (ValueError, TypeError):
                page_number = idx + 1

            metadata = {
                "source": display_name,
                "page": page_number,
                "total_pages": total_pages,
                "doc_id": file_hash[:16],
                "doc_hash": file_hash,
                "ingested_at": ingested_at,
                "file_type": "pdf",
                "char_count": len(text),
            }
            for key in ("title", "author"):
                val = doc.metadata.get(key)
                if isinstance(val, str) and val.strip():
                    metadata[key] = val.strip()[:200]

            documents.append(Document(page_content=text, metadata=metadata))

        if not documents:
            raise ValueError(
                f"PDF '{display_name}' contains no extractable text (it may be scanned/image-only)."
            )

        logger.info(
            "Loaded %d non-empty page(s) out of %d from '%s' (doc_id=%s)",
            len(documents),
            total_pages,
            display_name,
            file_hash[:16],
        )
        return documents

    @staticmethod
    def load_from_bytes(file_name: str, data: bytes, temp_dir: str | Path) -> list[Document]:
        """Validate, write temporarily, extract text + metadata, and clean up safely."""
        clean_name = sanitize_filename(file_name)
        validate_pdf_bytes(clean_name, data)
        file_hash = compute_sha256_bytes(data)

        staging = Path(temp_dir)
        staging.mkdir(parents=True, exist_ok=True)
        tmp_path = staging / f"{file_hash[:16]}_{clean_name}"
        try:
            tmp_path.write_bytes(data)
            return PDFLoader.load_pdf(tmp_path, source_name=clean_name, doc_hash=file_hash)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    @staticmethod
    def read_uploaded_stream(stream: BinaryIO) -> bytes:
        """Read bytes safely from a Streamlit UploadedFile without leaving cursor at EOF."""
        stream.seek(0)
        payload = stream.read()
        stream.seek(0)
        return payload
