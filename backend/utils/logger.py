"""
backend/utils/logger.py
=======================
Production-grade structured logging using structlog.

Features:
- JSON rendering for production (LOG_ENV=production)
- Colored console rendering for development (default)
- Per-request context via contextvars.ContextVar
- `get_logger(name)` factory
- `bind_request_id(request_id)` context binder
- `@log_execution_time` decorator
- Log level controlled via LOG_LEVEL env var (default: INFO)

Key fix:
  structlog.stdlib.add_logger_name requires a stdlib-backed logger.
  We use WriteLoggerFactory (stdlib integration) so structlog routes
  through Python's logging module, which has a .name attribute.
  This means all structlog output also flows through logging handlers
  (uvicorn, third-party libs) in a unified way.
"""

from __future__ import annotations

import functools
import logging
import os
import time
import uuid
from contextvars import ContextVar
from typing import Any, Callable, TypeVar, cast

import structlog
from structlog.types import EventDict, Processor

# ---------------------------------------------------------------------------
# Environment configuration
# ---------------------------------------------------------------------------

_LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()
_LOG_ENV: str = os.getenv("LOG_ENV", "development").lower()
_IS_PRODUCTION: bool = _LOG_ENV == "production"

# ---------------------------------------------------------------------------
# Context variable for request ID propagation
# ---------------------------------------------------------------------------

_request_id_var: ContextVar[str] = ContextVar("request_id", default="")

# ---------------------------------------------------------------------------
# Custom processors
# ---------------------------------------------------------------------------


def _add_request_id(
    logger: Any,
    method: str,
    event_dict: EventDict,
) -> EventDict:
    """Inject the current request_id into every log record."""
    request_id = _request_id_var.get("")
    if request_id:
        event_dict["request_id"] = request_id
    return event_dict


# ---------------------------------------------------------------------------
# Configure structlog
# ---------------------------------------------------------------------------


def _configure_structlog() -> None:
    """
    Configure structlog to use stdlib integration.

    Using stdlib integration (WriteLoggerFactory + stdlib.LoggerFactory) means:
    - structlog.get_logger() returns a BoundLogger backed by a stdlib Logger
    - stdlib Logger HAS a .name attribute → add_logger_name works correctly
    - All log output flows through Python's logging system → unified with
      uvicorn, httpx, sqlalchemy, etc.
    """
    # Shared pre-processors (run before the final renderer)
    shared_processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        _add_request_id,
        structlog.stdlib.add_logger_name,       # needs stdlib logger — now works
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.ExceptionRenderer(),
        structlog.processors.UnicodeDecoder(),
        structlog.processors.TimeStamper(fmt="iso", utc=True),
    ]

    if _IS_PRODUCTION:
        # JSON lines — machine-parseable for log aggregators (Datadog, Loki, etc.)
        structlog.configure(
            processors=shared_processors + [structlog.processors.JSONRenderer()],
            wrapper_class=structlog.make_filtering_bound_logger(
                logging.getLevelName(_LOG_LEVEL)
            ),
            context_class=dict,
            logger_factory=structlog.stdlib.LoggerFactory(),
            cache_logger_on_first_use=True,
        )
    else:
        # Human-friendly colored console output for development
        structlog.configure(
            processors=shared_processors + [structlog.dev.ConsoleRenderer(colors=True)],
            wrapper_class=structlog.make_filtering_bound_logger(
                logging.getLevelName(_LOG_LEVEL)
            ),
            context_class=dict,
            logger_factory=structlog.stdlib.LoggerFactory(),
            cache_logger_on_first_use=True,
        )

    # Configure the stdlib root logger so third-party libraries
    # (httpx, uvicorn, sqlalchemy, etc.) output at the same level.
    logging.basicConfig(
        format="%(message)s",
        level=getattr(logging, _LOG_LEVEL, logging.INFO),
        force=True,
    )


_configure_structlog()

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_logger(name: str) -> structlog.BoundLogger:
    """
    Return a structlog BoundLogger bound to *name*.

    Usage::

        log = get_logger(__name__)
        log.info("service started", port=8000)
    """
    return structlog.get_logger(name)


def bind_request_id(request_id: str | None = None) -> str:
    """
    Bind a UUID4 request ID to the current context-var and to structlog's
    async-safe context.

    Parameters
    ----------
    request_id:
        If provided, use this value; otherwise a new UUID4 is generated.

    Returns
    -------
    str
        The request ID that was bound.
    """
    rid = request_id or str(uuid.uuid4())
    _request_id_var.set(rid)
    structlog.contextvars.bind_contextvars(request_id=rid)
    return rid


def clear_request_id() -> None:
    """Clear the request ID from both the ContextVar and structlog context."""
    _request_id_var.set("")
    structlog.contextvars.clear_contextvars()


# ---------------------------------------------------------------------------
# Decorator
# ---------------------------------------------------------------------------

F = TypeVar("F", bound=Callable[..., Any])


def log_execution_time(func: F) -> F:
    """
    Decorator that logs the wall-clock execution time of *func*.

    Works for both synchronous and asynchronous functions.

    Usage::

        @log_execution_time
        def ingest_documents(paths): ...

        @log_execution_time
        async def retrieve(query): ...
    """
    import asyncio

    _log = get_logger(func.__module__)
    qualified_name = f"{func.__module__}.{func.__qualname__}"

    if asyncio.iscoroutinefunction(func):

        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                result = await func(*args, **kwargs)
                elapsed = time.perf_counter() - start
                _log.debug(
                    "function executed",
                    function=qualified_name,
                    duration_seconds=round(elapsed, 6),
                    status="success",
                )
                return result
            except Exception:
                elapsed = time.perf_counter() - start
                _log.warning(
                    "function raised exception",
                    function=qualified_name,
                    duration_seconds=round(elapsed, 6),
                    status="error",
                )
                raise

        return cast(F, async_wrapper)

    else:

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                elapsed = time.perf_counter() - start
                _log.debug(
                    "function executed",
                    function=qualified_name,
                    duration_seconds=round(elapsed, 6),
                    status="success",
                )
                return result
            except Exception:
                elapsed = time.perf_counter() - start
                _log.warning(
                    "function raised exception",
                    function=qualified_name,
                    duration_seconds=round(elapsed, 6),
                    status="error",
                )
                raise

        return cast(F, sync_wrapper)
