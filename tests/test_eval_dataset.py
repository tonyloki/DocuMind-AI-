"""Evaluation test on the synthetic labelled QA dataset."""

from __future__ import annotations

from config import EVAL_DATASET_PATH
from services.evaluation import evaluate_retriever, load_eval_dataset
from services.rag import HybridRetriever
from services.reranker import Reranker
from services.vector_db import VectorDB


def test_hybrid_rerank_meets_quality_bar(indexed_sample_db: VectorDB) -> None:
    dataset = load_eval_dataset(EVAL_DATASET_PATH)
    retriever = HybridRetriever(indexed_sample_db, reranker=Reranker())

    res = evaluate_retriever(
        retriever,
        dataset,
        mode="hybrid",
        top_k=8,
        rerank_top_n=4,
        use_reranker=True,
        min_rerank_score=-3.5,
    )
    m = res["metrics"]
    assert res["answerable_count"] == 10
    assert res["unanswerable_count"] == 3
    assert m["hit_rate_at_n"] >= 0.90
    assert m["mrr"] >= 0.80
    assert m["keyword_coverage"] >= 0.85
    assert m["abstention_rate"] >= 0.66

