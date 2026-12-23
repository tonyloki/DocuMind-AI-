"""Central configuration for DocuMind AI.

Loads environment variables from `.env` and defines default paths, model names,
chunking parameters, retrieval bounds, and validation constants.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

# Persistent ChromaDB settings
_raw_db_dir = os.getenv("CHROMA_DB_DIR", "chroma_db").strip() or "chroma_db"
DB_DIRECTORY = str(
    (PROJECT_ROOT / _raw_db_dir)
    if not Path(_raw_db_dir).is_absolute()
    else Path(_raw_db_dir)
)
CHROMA_COLLECTION_NAME = (
    os.getenv("CHROMA_COLLECTION_NAME", "documind_chunks").strip() or "documind_chunks"
)

# Uploaded document metadata & temporary staging directory
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
SAMPLE_DOCS_DIR = PROJECT_ROOT / "data" / "sample_docs"
EVAL_DATASET_PATH = PROJECT_ROOT / "data" / "eval_dataset.json"

# Embedding & Cross-Encoder reranker models (Hugging Face)
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
).strip()

RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L6-v2",
).strip()

# Groq LLM configuration (never hardcode API keys!)
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
GROQ_AVAILABLE_MODELS = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
)
GROQ_TEMPERATURE = float(os.getenv("GROQ_TEMPERATURE", "0.0"))

# Default chunking parameters
DEFAULT_CHUNK_SIZE = int(os.getenv("DEFAULT_CHUNK_SIZE", "800"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("DEFAULT_CHUNK_OVERLAP", "150"))

# Default retrieval & reranking parameters
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "8"))
DEFAULT_RERANK_TOP_N = int(os.getenv("DEFAULT_RERANK_TOP_N", "4"))
DEFAULT_RRF_K = 60
DEFAULT_MIN_RELEVANCE_SCORE = float(os.getenv("DEFAULT_MIN_RELEVANCE_SCORE", "-3.5"))
DEFAULT_SEMANTIC_MIN_SCORE = 0.25

# Conversational memory
MAX_MEMORY_TURNS = int(os.getenv("MAX_MEMORY_TURNS", "6"))

# Upload validation
MAX_UPLOAD_SIZE_MB = 50
ALLOWED_EXTENSIONS = (".pdf",)

# Supported retrieval strategies
RETRIEVAL_MODES = ("hybrid", "semantic", "bm25")

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").strip().upper()


def get_groq_api_key() -> str | None:
    """Return the configured Groq API key without exposing it in logs."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key or key.lower().startswith("your_groq_api_key"):
        return None
    return key


def is_groq_configured() -> bool:
    """Return True when a non-placeholder GROQ_API_KEY is available."""
    return get_groq_api_key() is not None
