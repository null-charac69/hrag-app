"""
backend/utils/__init__.py
=========================
Public surface of the ``backend.utils`` package.

Re-exports
----------
From ``backend.utils.logger``
    get_logger              – structlog BoundLogger factory
    bind_request_id         – bind a UUID request ID to the current context
    clear_request_id        – clear the request ID from the current context
    log_execution_time      – decorator: log wall-clock duration of a function

From ``backend.utils.metrics``
    Counters
        rag_requests_total
        rag_documents_ingested_total
        rag_chunks_stored_total
    Histograms
        rag_request_duration_seconds
        rag_retrieval_duration_seconds
        rag_reranking_duration_seconds
        rag_llm_duration_seconds
        rag_citation_verification_score
    Context manager / helpers
        track_request
        observe_retrieval
        observe_reranking
        observe_llm
        observe_citation_scores
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Logger exports
# ---------------------------------------------------------------------------
from utils.logger import (
    bind_request_id,
    clear_request_id,
    get_logger,
    log_execution_time,
)

# ---------------------------------------------------------------------------
# Metrics exports
# ---------------------------------------------------------------------------
from utils.metrics import (
    observe_citation_scores,
    observe_llm,
    observe_reranking,
    observe_retrieval,
    rag_chunks_stored_total,
    rag_citation_verification_score,
    rag_documents_ingested_total,
    rag_llm_duration_seconds,
    rag_reranking_duration_seconds,
    rag_request_duration_seconds,
    rag_requests_total,
    rag_retrieval_duration_seconds,
    track_request,
)

__all__: list[str] = [
    # logger
    "get_logger",
    "bind_request_id",
    "clear_request_id",
    "log_execution_time",
    # metrics – counters
    "rag_requests_total",
    "rag_documents_ingested_total",
    "rag_chunks_stored_total",
    # metrics – histograms
    "rag_request_duration_seconds",
    "rag_retrieval_duration_seconds",
    "rag_reranking_duration_seconds",
    "rag_llm_duration_seconds",
    "rag_citation_verification_score",
    # metrics – helpers
    "track_request",
    "observe_retrieval",
    "observe_reranking",
    "observe_llm",
    "observe_citation_scores",
]
