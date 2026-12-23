"""Tests for configurable text chunking, overlap validation, and metadata propagation."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from services.chunker import Chunker


def test_chunk_preserves_metadata_and_creates_unique_ids() -> None:
    text = ("Paragraph about Zero-Trust security and FIDO2 authentication. " * 25).strip()
    docs = [
        Document(
            page_content=text,
            metadata={"source": "sec.pdf", "page": 3, "doc_id": "abc123", "doc_hash": "hash123"},
        )
    ]
    chunks = Chunker.split(docs, chunk_size=400, chunk_overlap=80)
    assert len(chunks) >= 3
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(c.metadata["source"] == "sec.pdf" for c in chunks)
    assert all(c.metadata["page"] == 3 for c in chunks)
    assert all(c.metadata["chunk_size_cfg"] == 400 for c in chunks)
    assert all(c.metadata["chunk_overlap_cfg"] == 80 for c in chunks)


def test_chunk_validation_errors() -> None:
    with pytest.raises(ValueError, match="between 100 and 4000"):
        Chunker.split([], chunk_size=50, chunk_overlap=10)

    with pytest.raises(ValueError, match="cannot be negative"):
        Chunker.split([], chunk_size=500, chunk_overlap=-5)

    with pytest.raises(ValueError, match="strictly smaller"):
        Chunker.split([], chunk_size=500, chunk_overlap=500)

