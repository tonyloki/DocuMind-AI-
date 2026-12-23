"""Hugging Face embedding model wrapper with process-level caching.

Provides normalized CPU sentence embeddings compatible with ChromaDB cosine search.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from config import EMBEDDING_MODEL
from utils.logging_utils import get_logger

logger = get_logger("embeddings")


@lru_cache(maxsize=2)
def _load_cached_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    logger.info("Loading Hugging Face embedding model: %s", model_name)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


class EmbeddingModel:
    """Factory for normalized Hugging Face sentence embeddings."""

    @staticmethod
    def load_embeddings(model_name: str | None = None) -> HuggingFaceEmbeddings:
        target = (model_name or EMBEDDING_MODEL).strip()
        if not target:
            raise ValueError("Embedding model name cannot be empty.")
        return _load_cached_embeddings(target)

