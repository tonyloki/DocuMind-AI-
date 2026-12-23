"""Retrieval evaluation utilities for DocuMind AI.

Computes standard Information Retrieval (IR) metrics — HitRate@N, Precision@N,
Recall@N, MRR, and keyword coverage — alongside irrelevant-question abstention rate
against a labelled question-answer dataset.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from services.rag import HybridRetriever, RAGService


def load_eval_dataset(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {file_path}")
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "items" in data:
        return list(data["items"])
    if isinstance(data, list):
        return data
    raise ValueError("Evaluation dataset must be a JSON list or an object with an 'items' list.")


def evaluate_retriever(
    retriever: HybridRetriever,
    dataset: list[dict[str, Any]],
    *,
    mode: str = "hybrid",
    top_k: int = 8,
    rerank_top_n: int = 4,
    use_reranker: bool = True,
    min_rerank_score: float = -3.5,
) -> dict[str, Any]:
    answerable = [item for item in dataset if item.get("answerable", True)]
    unanswerable = [item for item in dataset if not item.get("answerable", True)]

    per_query: list[dict[str, Any]] = []
    hits = 0
    mrr_sum = 0.0
    precision_sum = 0.0
    recall_sum = 0.0
    keyword_hit_sum = 0.0

    for item in answerable:
        q = item["question"]
        expected_source = str(item["expected_source"])
        expected_page = int(item["expected_page"])
        expected_keywords = [str(kw).lower() for kw in item.get("expected_keywords", [])]

        candidates = retriever.retrieve(
            q,
            mode=mode,
            top_k=top_k,
            rerank_top_n=rerank_top_n,
            use_reranker=use_reranker,
        )

        relevant_flags = [
            (
                str(c.doc.metadata.get("source")) == expected_source
                and int(c.doc.metadata.get("page", -1)) == expected_page
            )
            for c in candidates
        ]

        hit = any(relevant_flags)
        if hit:
            hits += 1
            first_rank = relevant_flags.index(True) + 1
            mrr_sum += 1.0 / first_rank
        else:
            first_rank = None

        num_rel = sum(1 for f in relevant_flags if f)
        precision_k = num_rel / len(candidates) if candidates else 0.0
        recall_k = 1.0 if hit else 0.0

        combined_text = " ".join(c.doc.page_content.lower() for c in candidates)
        if expected_keywords:
            kw_score = sum(1 for kw in expected_keywords if kw in combined_text) / len(expected_keywords)
        else:
            kw_score = 1.0 if hit else 0.0

        precision_sum += precision_k
        recall_sum += recall_k
        keyword_hit_sum += kw_score

        per_query.append(
            {
                "id": item.get("id"),
                "question": q,
                "answerable": True,
                "expected": f"{expected_source} p.{expected_page}",
                "hit": hit,
                "first_rank": first_rank,
                "precision_at_n": round(precision_k, 3),
                "keyword_coverage": round(kw_score, 3),
                "top_retrieved": (
                    f"{candidates[0].doc.metadata.get('source')} p.{candidates[0].doc.metadata.get('page')}"
                    if candidates
                    else None
                ),
            }
        )

    abstentions_correct = 0
    for item in unanswerable:
        q = item["question"]
        candidates = retriever.retrieve(
            q,
            mode=mode,
            top_k=top_k,
            rerank_top_n=rerank_top_n,
            use_reranker=use_reranker,
        )
        is_rel, reason = RAGService.assess_relevance(
            candidates,
            mode=mode,
            use_reranker=use_reranker,
            min_rerank_score=min_rerank_score,
        )
        abstained = not is_rel
        if abstained:
            abstentions_correct += 1
        per_query.append(
            {
                "id": item.get("id"),
                "question": q,
                "answerable": False,
                "expected": "ABSTAIN",
                "abstained": abstained,
                "reason": reason,
            }
        )

    n_ans = len(answerable)
    n_unans = len(unanswerable)

    return {
        "config": {
            "mode": mode,
            "top_k": top_k,
            "rerank_top_n": rerank_top_n,
            "use_reranker": use_reranker,
        },
        "answerable_count": n_ans,
        "unanswerable_count": n_unans,
        "metrics": {
            "hit_rate_at_n": round((hits / n_ans) if n_ans else 0.0, 4),
            "precision_at_n": round((precision_sum / n_ans) if n_ans else 0.0, 4),
            "recall_at_n": round((recall_sum / n_ans) if n_ans else 0.0, 4),
            "mrr": round((mrr_sum / n_ans) if n_ans else 0.0, 4),
            "keyword_coverage": round((keyword_hit_sum / n_ans) if n_ans else 0.0, 4),
            "abstention_rate": round((abstentions_correct / n_unans) if n_unans else 0.0, 4),
        },
        "details": per_query,
    }
