"""Domain-agnostic BM25 keyword retrieval using rank_bm25."""

from __future__ import annotations

import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
        "and", "or", "but", "if", "then", "than", "that", "this", "these",
        "those", "it", "its", "what", "which", "who", "whom", "how", "when",
        "where", "why", "do", "does", "did", "can", "could", "should", "would",
        "will", "shall", "may", "might", "about", "into", "over", "under",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization with lightweight stopword removal."""
    tokens = _TOKEN_RE.findall((text or "").lower())
    filtered = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    return filtered if filtered else tokens


class BM25Retriever:
    """In-memory BM25Okapi keyword index built from persisted Document chunks."""

    def __init__(self, documents: list[Document]) -> None:
        self.documents = list(documents)
        self._corpus_tokens = [tokenize(doc.page_content) for doc in self.documents]
        non_empty = any(bool(toks) for toks in self._corpus_tokens)
        self._bm25 = BM25Okapi(self._corpus_tokens) if (self.documents and non_empty) else None

    def search(self, query: str, k: int = 8) -> list[tuple[Document, float]]:
        if not self.documents or self._bm25 is None or k <= 0:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        scores = self._bm25.get_scores(q_tokens)
        ranked = sorted(
            ((idx, float(score)) for idx, score in enumerate(scores)),
            key=lambda pair: pair[1],
            reverse=True,
        )[:k]

        results: list[tuple[Document, float]] = []
        for idx, score in ranked:
            if score > 0.0:
                results.append((self.documents[idx], round(score, 6)))
        return results
