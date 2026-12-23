"""Logging and safe error-formatting utilities for DocuMind AI."""

from __future__ import annotations

import logging
import re
import sys

from config import LOG_LEVEL

_SECRET_PATTERN = re.compile(r"(gsk_[A-Za-z0-9]{10,}|Bearer\s+[A-Za-z0-9._\-]+)")


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure application-wide logging cleanly without duplicating handlers."""
    root_logger = logging.getLogger("documind")
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        root_logger.addHandler(handler)
    resolved = getattr(logging, (level or LOG_LEVEL).upper(), logging.INFO)
    root_logger.setLevel(resolved)
    root_logger.propagate = False
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the documind namespace."""
    configure_logging()
    return logging.getLogger(f"documind.{name}")


def sanitize_error_message(error: Exception | str) -> str:
    """Strip any accidentally echoed API keys or bearer tokens from error messages."""
    text = str(error)
    return _SECRET_PATTERN.sub("[REDACTED]", text)

