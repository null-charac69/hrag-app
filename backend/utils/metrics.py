"""
backend/utils/metrics.py
========================
Prometheus metrics definitions for the Hybrid RAG pipeline.

Metrics
-------
Counters
  rag_requests_total              – total API requests (labels: endpoint, status)
  rag_documents_ingested_total    – total source documents ingested
  rag_chunks_stored_total         – total chunks written to the vector store

Histograms
  rag_request_duration_seconds    – end-to-end request latency (label: endpoint)
  rag_retrieval_duration_seconds  – combined dense+sparse retrieval latency
  rag_reranking_duration_seconds  – cross-encoder reranking latency
  rag_llm_duration_seconds        – LLM generation latency
  rag_citation_verification_score – citation confidence score  (buckets 0–1)

Context manager
  track_request(endpoint)         – records duration + increments counter
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Generator

from prometheus_client import Counter, Histogram, CollectorRegistry, REGISTRY

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
# We use the default REGISTRY so that the standard /metrics endpoint (exposed
# by prometheus_client's make_asgi_app or make_wsgi_app) picks these up
# automatically.  If you need an isolated registry for testing, pass
# `registry=<your_registry>` to each metric constructor.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Counters
# ---------------------------------------------------------------------------

rag_requests_total = Counter(
    name="rag_requests_total",
    documentation=(
        "Total number of RAG API requests, partitioned by endpoint and final status."
    ),
    labelnames=["endpoint", "status"],
)
"""
Labels
------
endpoint : str
    The logical API endpoint name, e.g. ``/query``, ``/ingest``.
status : str
    ``"success"`` | ``"error"`` | ``"timeout"`` etc.

Usage::

    rag_requests_total.labels(endpoint="/query", status="success").inc()
"""

rag_documents_ingested_total = Counter(
    name="rag_documents_ingested_total",
    documentation="Total number of source documents submitted for ingestion.",
)
"""
Usage::

    rag_documents_ingested_total.inc(len(documents))
"""

rag_chunks_stored_total = Counter(
    name="rag_chunks_stored_total",
    documentation="Total number of text chunks written to the vector store.",
)
"""
Usage::

    rag_chunks_stored_total.inc(len(chunks))
"""

# ---------------------------------------------------------------------------
# Histograms
# ---------------------------------------------------------------------------

_DEFAULT_LATENCY_BUCKETS = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
)

rag_request_duration_seconds = Histogram(
    name="rag_request_duration_seconds",
    documentation="Wall-clock duration of end-to-end RAG API requests.",
    labelnames=["endpoint"],
    buckets=_DEFAULT_LATENCY_BUCKETS,
)
"""
Labels
------
endpoint : str
    The logical API endpoint name.

Usage::

    with rag_request_duration_seconds.labels(endpoint="/query").time():
        result = await handle_query(...)
"""

rag_retrieval_duration_seconds = Histogram(
    name="rag_retrieval_duration_seconds",
    documentation=(
        "Wall-clock duration of the hybrid retrieval step "
        "(dense vector search + BM25 + RRF fusion)."
    ),
    buckets=_DEFAULT_LATENCY_BUCKETS,
)
"""
Usage::

    with rag_retrieval_duration_seconds.time():
        candidates = await retriever.retrieve(query)
"""

rag_reranking_duration_seconds = Histogram(
    name="rag_reranking_duration_seconds",
    documentation="Wall-clock duration of the cross-encoder reranking step.",
    buckets=_DEFAULT_LATENCY_BUCKETS,
)
"""
Usage::

    with rag_reranking_duration_seconds.time():
        reranked = reranker.rerank(candidates, query)
"""

rag_llm_duration_seconds = Histogram(
    name="rag_llm_duration_seconds",
    documentation="Wall-clock duration of the LLM generation step (Groq API call).",
    buckets=_DEFAULT_LATENCY_BUCKETS,
)
"""
Usage::

    with rag_llm_duration_seconds.time():
        answer = await llm.generate(prompt)
"""

rag_citation_verification_score = Histogram(
    name="rag_citation_verification_score",
    documentation=(
        "Distribution of per-citation attribution confidence scores "
        "in the [0, 1] range.  Values near 1 indicate high-confidence attributions."
    ),
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
"""
Usage::

    for score in citation_scores:
        rag_citation_verification_score.observe(score)
"""

# ---------------------------------------------------------------------------
# Convenience context manager
# ---------------------------------------------------------------------------


@contextmanager
def track_request(endpoint: str) -> Generator[None, None, None]:
    """
    Context manager that:

    1. Records the wall-clock duration of the enclosed block in
       ``rag_request_duration_seconds`` (labelled by *endpoint*).
    2. Increments ``rag_requests_total`` with the appropriate *status*
       (``"success"`` on clean exit, ``"error"`` on any exception).

    Parameters
    ----------
    endpoint : str
        The logical API endpoint name, e.g. ``"/query"`` or ``"/ingest"``.

    Usage::

        async def handle_query(request):
            with track_request(endpoint="/query"):
                return await pipeline.run(request.query)
    """
    start = time.perf_counter()
    status = "success"
    try:
        yield
    except Exception:
        status = "error"
        raise
    finally:
        duration = time.perf_counter() - start
        rag_request_duration_seconds.labels(endpoint=endpoint).observe(duration)
        rag_requests_total.labels(endpoint=endpoint, status=status).inc()


# ---------------------------------------------------------------------------
# Helper: observe retrieval / reranking / llm durations programmatically
# ---------------------------------------------------------------------------


def observe_retrieval(duration_seconds: float) -> None:
    """Record a retrieval step duration (in seconds)."""
    rag_retrieval_duration_seconds.observe(duration_seconds)


def observe_reranking(duration_seconds: float) -> None:
    """Record a reranking step duration (in seconds)."""
    rag_reranking_duration_seconds.observe(duration_seconds)


def observe_llm(duration_seconds: float) -> None:
    """Record an LLM generation step duration (in seconds)."""
    rag_llm_duration_seconds.observe(duration_seconds)


def observe_citation_scores(scores: list[float]) -> None:
    """
    Record a list of citation confidence scores.

    Parameters
    ----------
    scores : list[float]
        Each score must be in the range [0, 1].
    """
    for score in scores:
        rag_citation_verification_score.observe(max(0.0, min(1.0, score)))
