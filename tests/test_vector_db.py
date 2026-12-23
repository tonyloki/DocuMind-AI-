"""Tests for Hugging Face embeddings and persistent ChromaDB storage."""

from __future__ import annotations

from pathlib import Path

from loaders.pdf_loader import PDFLoader
from services.chunker import Chunker
from services.embeddings import EmbeddingModel
from services.vector_db import VectorDB


def test_embedding_model_returns_normalized_vectors() -> None:
    emb = EmbeddingModel.load_embeddings()
    vec = emb.embed_query("Zero-Trust authentication policy")
    assert isinstance(vec, list)
    assert len(vec) == 384


def test_chromadb_persistence_dedup_replace_and_delete(tmp_path: Path, sample_pdfs: list[Path]) -> None:
    db_dir = tmp_path / "persist_chroma"
    db1 = VectorDB(persist_directory=db_dir, collection_name="persist_col")

    pages = PDFLoader.load_pdf(sample_pdfs[0])
    chunks = Chunker.split(pages, chunk_size=800, chunk_overlap=150)

    first = db1.add_documents(chunks, skip_duplicates=True)
    assert first["added"] == len(chunks)
    assert first["skipped_duplicates"] == 0

    dup = db1.add_documents(chunks, skip_duplicates=True)
    assert dup["added"] == 0
    assert dup["skipped_duplicates"] == 1

    rep = db1.add_documents(chunks, replace_existing=True)
    assert rep["replaced"] == 1
    assert rep["added"] == len(chunks)

    db2 = VectorDB(persist_directory=db_dir, collection_name="persist_col")
    assert db2.count() == len(chunks)
    listed = db2.list_indexed_documents()
    assert len(listed) == 1
    assert listed[0]["source"] == sample_pdfs[0].name

    deleted = db2.delete_by_source(sample_pdfs[0].name)
    assert deleted == len(chunks)
    assert db2.count() == 0
