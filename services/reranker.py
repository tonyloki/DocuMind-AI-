"""Cross-Encoder reranking service for DocuMind AI.

Uses a CrossEncoder model (`cross-encoder/ms-marco-MiniLM-L6-v2` by default) to
jointly score (query, passage) pairs for sharper final passage ordering.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from config import RERANKER_MODEL
from utils.logging_utils import get_logger

logger = get_logger("reranker")


@lru_cache(maxsize=2)
def _load_cached_cross_encoder(model_name: str) -> CrossEncoder:
    logger.info("Loading Cross-Encoder reranker model: %s", model_name)
    return CrossEncoder(model_name, device="cpu")


class Reranker:
    """Cross-encoder reranker returning documents ordered by joint relevance logit."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = (model_name or RERANKER_MODEL).strip()
        self.model: CrossEncoder = _load_cached_cross_encoder(self.model_name)

    def rerank_with_scores(
        self,
        query: str,
        documents: list[Document],
        top_n: int = 4,
    ) -> list[tuple[Document, float]]:
        if not documents or top_n <= 0:
            return []

        pairs = [(query, doc.page_content) for doc in documents]
        raw_scores: Any = self.model.predict(pairs)
        scored = [(doc, float(score)) for doc, score in zip(documents, raw_scores)]
        scored.sort(key=lambda item: item[1], reverse=True)
        return [(doc, round(score, 4)) for doc, score in scored[:top_n]]

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_n: int = 4,
    ) -> list[Document]:
        return [doc for doc, _ in self.rerank_with_scores(query, documents, top_n=top_n)]
