"""
API Pydantic models — Request and response schemas for all endpoints.

Using Pydantic v2 models for automatic validation, serialization,
and OpenAPI documentation generation (FastAPI integrates natively).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator


# ── Ingestion ─────────────────────────────────────────────────────────────────

class URLIngestRequest(BaseModel):
    url: str = Field(..., description="Web URL to fetch and ingest")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional additional metadata to attach to all chunks",
    )

    @field_validator("url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        from urllib.parse import urlparse
        parsed = urlparse(v)
        if not parsed.scheme or not parsed.netloc:
            raise ValueError("Invalid URL — must include scheme and domain")
        return v


class IngestionResponse(BaseModel):
    doc_id: str
    source_file: str
    source_type: str
    chunk_count: int
    total_chars: int
    duration_seconds: float
    success: bool
    error: str | None = None


class DocumentInfo(BaseModel):
    doc_id: str
    source_file: str
    chunk_count: int


# ── Query ─────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User question")
    top_k: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Number of final chunks to use as context after reranking",
    )
    filter_doc_ids: list[str] | None = Field(
        default=None,
        description="Restrict retrieval to specific document IDs",
    )
    filter_source_files: list[str] | None = Field(
        default=None,
        description="Restrict retrieval to specific source files",
    )


class CitationDetail(BaseModel):
    source_key: str         # e.g. "SOURCE_1"
    source_file: str
    page_number: int | None = None
    chunk_id: str
    text_preview: str       # First 200 chars of the chunk


class CitationReport(BaseModel):
    is_grounded: bool
    grounding_score: float = Field(ge=0.0, le=1.0)
    invalid_citations: list[str] = Field(default_factory=list)
    overall_confidence: float = Field(ge=0.0, le=1.0)


class RetrievalDebugInfo(BaseModel):
    """Debug info about the retrieval pipeline timings."""
    candidates_before_rerank: int = 0
    final_chunks: int = 0
    embedding_time_ms: float = 0.0
    retrieval_time_ms: float = 0.0
    reranking_time_ms: float = 0.0
    total_retrieval_ms: float = 0.0


class QueryResponse(BaseModel):
    answer: str
    sources: list[CitationDetail]
    citation_report: CitationReport | None = None
    session_id: str | None = None
    latency_ms: float
    debug: RetrievalDebugInfo | None = None


# ── Chat ──────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = Field(
        default=None,
        description="Session ID for multi-turn conversation. Omit to start a new session.",
    )
    top_k: int = Field(default=10, ge=1, le=50)


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    sources: list[CitationDetail]
    citation_report: CitationReport | None = None
    latency_ms: float


class SessionInfo(BaseModel):
    session_id: str
    message_count: int = 0
    last_active: datetime | None = None
    created_at: datetime | None = None


class HistoryMessage(BaseModel):
    role: str
    content: str
    timestamp: datetime | None = None


# ── Evaluation ────────────────────────────────────────────────────────────────

class EvalSample(BaseModel):
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str | None = None


class EvaluationRequest(BaseModel):
    samples: list[EvalSample] = Field(
        ...,
        min_length=1,
        description="List of Q&A samples to evaluate",
    )
    include_recall: bool = Field(
        default=True,
        description="Include context_recall metric (requires ground_truth in samples)",
    )


class RAGASScores(BaseModel):
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None


class EvaluationResponse(BaseModel):
    ragas_scores: RAGASScores
    num_samples: int
    duration_seconds: float
    errors: list[str] = Field(default_factory=list)


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    qdrant: str
    version: str = "1.0.0"
    timestamp: datetime
