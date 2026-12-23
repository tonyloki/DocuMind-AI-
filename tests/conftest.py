"""Shared pytest fixtures for DocuMind AI tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import EVAL_DATASET_PATH, SAMPLE_DOCS_DIR  # noqa: E402
from loaders.pdf_loader import PDFLoader  # noqa: E402
from scripts.generate_sample_docs import generate_all  # noqa: E402
from services.chunker import Chunker  # noqa: E402
from services.vector_db import VectorDB  # noqa: E402


@pytest.fixture(scope="session")
def sample_pdfs() -> list[Path]:
    pdfs = sorted(SAMPLE_DOCS_DIR.glob("*.pdf"))
    if len(pdfs) < 3 or not EVAL_DATASET_PATH.exists():
        pdfs = generate_all(SAMPLE_DOCS_DIR, EVAL_DATASET_PATH)
    return sorted(pdfs)


@pytest.fixture
def temp_vector_db(tmp_path: Path) -> VectorDB:
    return VectorDB(
        persist_directory=tmp_path / "chroma_test",
        collection_name="test_documind",
    )


@pytest.fixture
def indexed_sample_db(temp_vector_db: VectorDB, sample_pdfs: list[Path]) -> VectorDB:
    pages = []
    for pdf in sample_pdfs:
        pages.extend(PDFLoader.load_pdf(pdf))
    chunks = Chunker.split(pages, chunk_size=800, chunk_overlap=150)
    temp_vector_db.add_documents(chunks)
    return temp_vector_db
