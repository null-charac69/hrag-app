"""
main.py — FastAPI application entrypoint.

Initializes all services, registers middleware, mounts routers, and
exposes health and metrics endpoints.

Production-grade setup:
- Lifespan context manager for startup/shutdown (FastAPI 0.95+ recommended pattern)
- CORS middleware configured for Streamlit frontend
- Request ID injection for distributed tracing
- Prometheus metrics endpoint
- Structured logging middleware
"""

import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from api.routes import chat, evaluate, ingest, query
from config import settings
from conversation import SessionManager, init_db
from retrieval.qdrant_store import QdrantStore
from utils.logger import bind_request_id, get_logger
from utils.metrics import rag_request_duration_seconds, rag_requests_total

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application startup and shutdown lifecycle management.

    FastAPI's lifespan replaces the deprecated @app.on_event pattern.
    Everything before `yield` runs at startup; everything after at shutdown.
    """
    # ── Startup ───────────────────────────────────────────────────────────────
    logger.info("Starting Hybrid RAG Pipeline", version="1.0.0")

    # Initialize SQLite database tables
    await init_db()
    logger.info("Database initialized")

    # Ensure Qdrant collection exists with correct schema
    store = QdrantStore()
    store.initialize_collection(recreate=False)
    logger.info("Qdrant collection ready", collection=settings.qdrant_collection_name)

    logger.info(
        "All services initialized — ready to serve requests",
        qdrant_url=settings.qdrant_url,
        groq_model=settings.groq_model,
        embedding_model=settings.dense_embedding_model,
    )

    yield  # Application runs here

    # ── Shutdown ──────────────────────────────────────────────────────────────
    logger.info("Hybrid RAG Pipeline shutting down")


# ── Application factory ────────────────────────────────────────────────────────

app = FastAPI(
    title="Hybrid RAG Pipeline",
    description=(
        "Production-grade Retrieval-Augmented Generation with hybrid search "
        "(dense + BM25 sparse), cross-encoder reranking, and citation verification. "
        "Built with Qdrant, BGE embeddings, and Groq LLM."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── Middleware ─────────────────────────────────────────────────────────────────

# CORS — allow Streamlit frontend (port 8501) to make API calls
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://frontend:8501",
        "http://127.0.0.1:8501",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """
    Per-request middleware that:
    1. Generates a unique request ID for distributed tracing
    2. Binds request ID to structlog context (appears in all log lines)
    3. Records request duration for Prometheus
    4. Adds X-Request-ID header to response
    """
    request_id = str(uuid.uuid4())[:8]
    bind_request_id(request_id)

    start = time.perf_counter()
    method = request.method
    path = request.url.path

    try:
        response: Response = await call_next(request)
        duration = (time.perf_counter() - start) * 1000

        # Record Prometheus metrics (skip metrics endpoint itself)
        if path != "/metrics":
            rag_requests_total.labels(
                endpoint=path, status=str(response.status_code)
            ).inc()
            rag_request_duration_seconds.labels(endpoint=path).observe(
                duration / 1000
            )

        logger.info(
            "Request processed",
            method=method,
            path=path,
            status=response.status_code,
            duration_ms=round(duration, 1),
        )

        response.headers["X-Request-ID"] = request_id
        return response

    except Exception as exc:
        duration = (time.perf_counter() - start) * 1000
        logger.error(
            "Request failed with unhandled exception",
            method=method,
            path=path,
            error=str(exc),
            duration_ms=round(duration, 1),
        )
        raise


# ── Routers ────────────────────────────────────────────────────────────────────

app.include_router(ingest.router)
app.include_router(query.router)
app.include_router(chat.router)
app.include_router(evaluate.router)


# ── Core endpoints ─────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health_check() -> dict[str, Any]:
    """
    Health check endpoint used by Docker Compose and load balancers.
    Returns Qdrant connectivity status and collection info.
    """
    qdrant_status = "ok"
    try:
        store = QdrantStore()
        store.get_collection_info()
    except Exception as exc:
        qdrant_status = f"error: {exc}"

    return {
        "status": "ok" if qdrant_status == "ok" else "degraded",
        "qdrant": qdrant_status,
        "version": "1.0.0",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "groq_model": settings.groq_model,
            "embedding_model": settings.dense_embedding_model,
            "collection": settings.qdrant_collection_name,
        },
    }


@app.get("/metrics", tags=["System"])
async def prometheus_metrics() -> PlainTextResponse:
    """Prometheus-compatible metrics endpoint. Scrape at /metrics."""
    return PlainTextResponse(
        content=generate_latest().decode("utf-8"),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.get("/", tags=["System"])
async def root() -> dict[str, str]:
    """Root endpoint — returns API info and links to documentation."""
    return {
        "name": "Hybrid RAG Pipeline API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
    }
