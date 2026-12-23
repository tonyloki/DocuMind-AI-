"""Persistent ChromaDB vector store management with duplicate document handling.

Supports ingestion with SHA-256 deduplication, document listing, replacement,
per-document deletion, collection reset, and disk persistence across restarts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import CHROMA_COLLECTION_NAME, DB_DIRECTORY
from services.embeddings import EmbeddingModel
from utils.logging_utils import get_logger

logger = get_logger("vector_db")


class VectorDB:
    """Manages a persistent ChromaDB collection backed by Hugging Face embeddings."""

    def __init__(
        self,
        persist_directory: str | Path | None = None,
        collection_name: str | None = None,
        embedding_model_name: str | None = None,
    ) -> None:
        self.persist_directory = str(Path(persist_directory or DB_DIRECTORY).resolve())
        self.collection_name = collection_name or CHROMA_COLLECTION_NAME
        self.embedding_model_name = embedding_model_name
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        self._embeddings = EmbeddingModel.load_embeddings(self.embedding_model_name)
        self._store = self._open_store()

    def _open_store(self) -> Chroma:
        return Chroma(
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
            embedding_function=self._embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )

    @property
    def store(self) -> Chroma:
        """Expose underlying LangChain Chroma vector store."""
        return self._store

    @staticmethod
    def create(
        documents: list[Document],
        persist_directory: str | Path | None = None,
        collection_name: str | None = None,
    ) -> Chroma:
        db = VectorDB(persist_directory=persist_directory, collection_name=collection_name)
        if documents:
            db.add_documents(documents)
        return db.store

    @staticmethod
    def load(
        persist_directory: str | Path | None = None,
        collection_name: str | None = None,
    ) -> Chroma:
        db = VectorDB(persist_directory=persist_directory, collection_name=collection_name)
        return db.store

    def has_document_hash(self, doc_hash: str) -> bool:
        if not doc_hash:
            return False
        res = self._store.get(where={"doc_hash": doc_hash}, include=[])
        return bool(res and res.get("ids"))

    def has_document_name(self, source_name: str) -> bool:
        if not source_name:
            return False
        res = self._store.get(where={"source": source_name}, include=[])
        return bool(res and res.get("ids"))

    def add_documents(
        self,
        chunks: list[Document],
        *,
        skip_duplicates: bool = True,
        replace_existing: bool = False,
    ) -> dict[str, Any]:
        if not chunks:
            return {"added": 0, "skipped_duplicates": 0, "replaced": 0, "doc_ids": []}

        by_doc: dict[str, list[Document]] = {}
        for chunk in chunks:
            doc_key = str(chunk.metadata.get("doc_hash") or chunk.metadata.get("source") or "unknown")
            by_doc.setdefault(doc_key, []).append(chunk)

        added_total = 0
        skipped_docs = 0
        replaced_docs = 0
        processed_doc_ids: list[str] = []

        for doc_key, doc_chunks in by_doc.items():
            sample_meta = doc_chunks[0].metadata
            doc_hash = str(sample_meta.get("doc_hash", ""))
            source_name = str(sample_meta.get("source", ""))

            exists_by_hash = bool(doc_hash and self.has_document_hash(doc_hash))
            exists_by_name = bool(source_name and self.has_document_name(source_name))

            if exists_by_hash or exists_by_name:
                if replace_existing:
                    if doc_hash:
                        self.delete_by_hash(doc_hash)
                    if source_name:
                        self.delete_by_source(source_name)
                    replaced_docs += 1
                elif skip_duplicates:
                    logger.info(
                        "Skipping duplicate document '%s' (doc_hash=%s)",
                        source_name,
                        doc_hash[:12],
                    )
                    skipped_docs += 1
                    continue

            ids = [
                str(c.metadata.get("chunk_id") or f"{doc_key[:12]}_{i}")
                for i, c in enumerate(doc_chunks)
            ]
            unique_ids: list[str] = []
            seen_ids: set[str] = set()
            for idx, cid in enumerate(ids):
                candidate = cid
                if candidate in seen_ids:
                    candidate = f"{cid}_{idx}"
                seen_ids.add(candidate)
                unique_ids.append(candidate)

            self._store.add_documents(documents=doc_chunks, ids=unique_ids)
            added_total += len(doc_chunks)
            processed_doc_ids.append(str(sample_meta.get("doc_id", doc_key[:16])))
            logger.info(
                "Indexed %d chunk(s) for '%s' into collection '%s'",
                len(doc_chunks),
                source_name,
                self.collection_name,
            )

        return {
            "added": added_total,
            "skipped_duplicates": skipped_docs,
            "replaced": replaced_docs,
            "doc_ids": processed_doc_ids,
        }

    def get_all_documents(self, source_filter: str | None = None) -> list[Document]:
        kwargs: dict[str, Any] = {"include": ["documents", "metadatas"]}
        if source_filter and source_filter != "All Files":
            kwargs["where"] = {"source": source_filter}

        data = self._store.get(**kwargs)
        texts = data.get("documents") or []
        metas = data.get("metadatas") or []
        ids = data.get("ids") or []

        docs: list[Document] = []
        for idx, text in enumerate(texts):
            if not text:
                continue
            meta = dict(metas[idx] or {})
            if idx < len(ids) and "chunk_id" not in meta:
                meta["chunk_id"] = ids[idx]
            docs.append(Document(page_content=text, metadata=meta))
        return docs

    def list_indexed_documents(self) -> list[dict[str, Any]]:
        data = self._store.get(include=["metadatas"])
        metas = data.get("metadatas") or []

        grouped: dict[str, dict[str, Any]] = {}
        for meta in metas:
            if not meta:
                continue
            source = str(meta.get("source", "Unknown PDF"))
            doc_id = str(meta.get("doc_id", source))
            entry = grouped.setdefault(
                source,
                {
                    "source": source,
                    "doc_id": doc_id,
                    "doc_hash": str(meta.get("doc_hash", "")),
                    "chunks": 0,
                    "pages_indexed": set(),
                    "total_pages": meta.get("total_pages", 0),
                    "ingested_at": str(meta.get("ingested_at", "")),
                },
            )
            entry["chunks"] += 1
            if meta.get("page") is not None:
                entry["pages_indexed"].add(meta["page"])
            if meta.get("total_pages"):
                entry["total_pages"] = max(int(entry["total_pages"] or 0), int(meta["total_pages"]))

        summary: list[dict[str, Any]] = []
        for item in sorted(grouped.values(), key=lambda x: x["source"].lower()):
            summary.append(
                {
                    "source": item["source"],
                    "doc_id": item["doc_id"],
                    "doc_hash": item["doc_hash"],
                    "chunks": item["chunks"],
                    "pages_indexed": len(item["pages_indexed"]),
                    "total_pages": item["total_pages"],
                    "ingested_at": item["ingested_at"],
                }
            )
        return summary

    def delete_by_source(self, source_name: str) -> int:
        existing = self._store.get(where={"source": source_name}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self._store.delete(ids=ids)
            logger.info("Deleted %d chunk(s) for source '%s'", len(ids), source_name)
        return len(ids)

    def delete_by_hash(self, doc_hash: str) -> int:
        existing = self._store.get(where={"doc_hash": doc_hash}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self._store.delete(ids=ids)
            logger.info("Deleted %d chunk(s) for doc_hash '%s'", len(ids), doc_hash[:12])
        return len(ids)

    def clear(self) -> int:
        existing = self._store.get(include=[])
        ids = existing.get("ids") or []
        if ids:
            self._store.delete(ids=ids)
            logger.info("Cleared %d chunk(s) from collection '%s'", len(ids), self.collection_name)
        return len(ids)

    def count(self) -> int:
        return int(self._store._collection.count())

    def similarity_search_with_relevance(
        self,
        query: str,
        *,
        k: int = 8,
        source_filter: str | None = None,
    ) -> list[tuple[Document, float]]:
        if self.count() == 0:
            return []

        kwargs: dict[str, Any] = {"k": k}
        if source_filter and source_filter != "All Files":
            kwargs["filter"] = {"source": source_filter}

        raw_results = self._store.similarity_search_with_score(query, **kwargs)
        results: list[tuple[Document, float]] = []
        for doc, distance in raw_results:
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            results.append((doc, round(similarity, 6)))
        return results
