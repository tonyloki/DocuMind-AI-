"""Configurable text chunking with validation and chunk-level metadata.

Splits extracted page documents into overlapping passages using
RecursiveCharacterTextSplitter while preserving citation metadata and unique chunk IDs.
"""

from __future__ import annotations

import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from utils.logging_utils import get_logger

logger = get_logger("chunker")


class Chunker:
    """Splits page Documents into overlapping chunks while preserving citation metadata."""

    @staticmethod
    def validate_params(chunk_size: int, chunk_overlap: int) -> None:
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
            raise ValueError("chunk_size must be an integer.")
        if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
            raise ValueError("chunk_overlap must be an integer.")
        if chunk_size < 100 or chunk_size > 4000:
            raise ValueError("chunk_size must be between 100 and 4000 characters.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")

    @staticmethod
    def split(
        docs: list[Document],
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> list[Document]:
        """Split Documents into chunks and attach deterministic chunk IDs and stats."""
        Chunker.validate_params(chunk_size, chunk_overlap)
        if not docs:
            return []

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

        raw_chunks = splitter.split_documents(docs)
        enriched: list[Document] = []
        per_doc_counter: dict[str, int] = {}

        for chunk in raw_chunks:
            text = (chunk.page_content or "").strip()
            if not text:
                continue

            meta = dict(chunk.metadata)
            doc_id = str(
                meta.get("doc_id")
                or hashlib.sha256(str(meta.get("source", "")).encode()).hexdigest()[:16]
            )
            idx = per_doc_counter.get(doc_id, 0)
            per_doc_counter[doc_id] = idx + 1

            chunk_hash = hashlib.sha256(
                f"{doc_id}:{meta.get('page', 0)}:{idx}:{text}".encode()
            ).hexdigest()[:16]
            meta["doc_id"] = doc_id
            meta["chunk_index"] = idx
            meta["chunk_id"] = f"{doc_id}_c{idx}_{chunk_hash[:8]}"
            meta["chunk_size_cfg"] = chunk_size
            meta["chunk_overlap_cfg"] = chunk_overlap
            meta["char_count"] = len(text)

            enriched.append(Document(page_content=text, metadata=meta))

        logger.info(
            "Split %d page(s) into %d chunk(s) (chunk_size=%d, chunk_overlap=%d)",
            len(docs),
            len(enriched),
            chunk_size,
            chunk_overlap,
        )
        return enriched
