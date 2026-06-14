"""
src/logger.py
-------------
Project-wide structured logger.
Uses structlog — every log line is output in JSON format,
allowing production log aggregators (Datadog, Loki) to parse it directly.

USAGE:
    from src.logger import get_logger
    log = get_logger(__name__)
    log.info("paper_fetched", count=5000, duration_s=42.1)
"""
from __future__ import annotations

import logging
import sys

import structlog


def setup_logging(level: str = "INFO") -> None:
    """Called once at application startup (in main or api.py)."""
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, level.upper(), logging.INFO),
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer() if sys.stdout.isatty()
            else structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, "INFO")
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.BoundLogger:
    """Each module obtains its own logger via this function."""
    return structlog.get_logger(name)
