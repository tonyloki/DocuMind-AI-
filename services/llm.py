"""Groq LLM factory using environment-variable-based credential management.

Validates API key presence and model parameters without hardcoding secrets.
"""

from __future__ import annotations

from langchain_groq import ChatGroq

from config import GROQ_MODEL, GROQ_TEMPERATURE, get_groq_api_key
from utils.logging_utils import get_logger

logger = get_logger("llm")


class LLM:
    """Factory for Groq-hosted chat models."""

    @staticmethod
    def load(
        model_name: str | None = None,
        temperature: float | None = None,
        api_key: str | None = None,
    ) -> ChatGroq:
        resolved_key = (api_key or "").strip() or get_groq_api_key()
        if not resolved_key:
            raise EnvironmentError(
                "GROQ_API_KEY is not configured. Copy .env.example to .env and set GROQ_API_KEY."
            )

        resolved_model = (model_name or GROQ_MODEL).strip()
        resolved_temp = GROQ_TEMPERATURE if temperature is None else float(temperature)
        if not (0.0 <= resolved_temp <= 2.0):
            raise ValueError("temperature must be between 0.0 and 2.0.")

        logger.info("Initializing Groq ChatGroq client (model=%s, temp=%.2f)", resolved_model, resolved_temp)
        return ChatGroq(
            model=resolved_model,
            api_key=resolved_key,
            temperature=resolved_temp,
            max_retries=2,
            timeout=45,
        )

