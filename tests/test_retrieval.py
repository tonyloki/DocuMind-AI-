"""Tests for semantic, BM25, hybrid RRF retrieval, and Cross-Encoder reranking."""

from __future__ import annotations

import pytest

from services.rag import HybridRetriever
from services.reranker import Reranker
from services.vector_db import VectorDB


def test_semantic_bm25_and_hybrid_retrieval(indexed_sample_db: VectorDB) -> None:
    retriever = HybridRetriever(indexed_sample_db, reranker=Reranker())
    query = "What are the RPO and RTO disaster recovery targets?"

    sem = retriever.retrieve(query, mode="semantic", top_k=6, rerank_top_n=3, use_reranker=False)
    assert len(sem) == 3
    assert sem[0].doc.metadata["source"] == "cloud_security_architecture.pdf"
    assert sem[0].doc.metadata["page"] == 2

    bm25 = retriever.retrieve(query, mode="bm25", top_k=6, rerank_top_n=3, use_reranker=False)
    assert len(bm25) >= 1
    assert bm25[0].doc.metadata["source"] == "cloud_security_architecture.pdf"

    hybrid = retriever.retrieve(query, mode="hybrid", top_k=8, rerank_top_n=3, use_reranker=True)
    assert len(hybrid) == 3
    assert hybrid[0].doc.metadata["source"] == "cloud_security_architecture.pdf"
    assert hybrid[0].doc.metadata["page"] == 2
    assert hybrid[0].rerank_score is not None


def test_source_filter_and_invalid_mode(indexed_sample_db: VectorDB) -> None:
    retriever = HybridRetriever(indexed_sample_db)
    hits = retriever.retrieve(
        "policy and compliance",
        mode="hybrid",
        top_k=5,
        rerank_top_n=3,
        use_reranker=False,
        source_filter="ai_governance_policy.pdf",
    )
    assert len(hits) >= 1
    assert all(h.doc.metadata["source"] == "ai_governance_policy.pdf" for h in hits)

    with pytest.raises(ValueError, match="Unsupported retrieval mode"):
        retriever.retrieve("test", mode="invalid_mode")

    with pytest.raises(ValueError, match="empty"):
        retriever.retrieve("   ")

