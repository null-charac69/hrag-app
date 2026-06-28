"""
Query API Routes
================
Single-turn RAG query endpoint for the Hybrid RAG pipeline.

Flow per request:
  1. Hybrid vector + BM25 search (with optional doc-ID filtering)
  2. Cross-encoder reranking
  3. RAG prompt construction
  4. LLM generation via Groq
  5. Citation verification
  6. Response assembly with debug info
"""

from __future__ import annotations

import time

import structlog
from fastapi import APIRouter, HTTPException, status

from api.models import (
    CitationDetail,
    CitationReport,
    QueryRequest,
    QueryResponse,
    RetrievalDebugInfo,
)
from generation.citation_verifier import CitationVerifier
from generation.groq_client import GroqClient
from generation.prompt_builder import PromptBuilder
from retrieval.hybrid_search import HybridSearchPipeline

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/query", tags=["Query"])


@router.post(
    "",
    response_model=QueryResponse,
    summary="Single-turn RAG query",
    description=(
        "Submit a natural-language question to the Hybrid RAG pipeline. "
        "The system performs hybrid dense + sparse retrieval, cross-encoder "
        "reranking, LLM answer generation (via Groq), and inline citation "
        "verification — returning a fully sourced answer."
    ),
)
async def query(request: QueryRequest) -> QueryResponse:
    """
    Execute a single-turn RAG query against the knowledge base.

    **Pipeline stages**

    1. **Hybrid Search** — Dense (Qdrant) + Sparse (BM25) retrieval fused via
       Reciprocal Rank Fusion, followed by cross-encoder reranking.
    2. **Prompt Building** — Constructs a system + user message list with the
       retrieved context injected.
    3. **LLM Generation** — Calls Groq with automatic retry / back-off.
    4. **Citation Verification** — Maps every factual claim in the answer back
       to a source chunk.

    **Errors**
    - `404 Not Found` — no relevant chunks found for the query.
    - `502 Bad Gateway` — upstream LLM call failed after retries.
    - `500 Internal Server Error` — unexpected pipeline failure.
    """
    log = logger.bind(query=request.query[:120], top_k=request.top_k)
    log.info("Received query request")
    wall_start = time.perf_counter()

    # ── 1. Hybrid search ────────────────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        search_result = await HybridSearchPipeline().search(
            query=request.query,
            top_k_rerank=request.top_k,
            filter_doc_ids=request.filter_doc_ids,
        )
    except Exception as exc:
        log.exception("Hybrid search failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retrieval error: {exc}",
        ) from exc

    retrieval_ms = (time.perf_counter() - t0) * 1_000

    if not search_result.chunks:
        log.warning("No chunks retrieved for query")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No relevant documents found for the given query. Upload documents first or try rephrasing.",
        )

    log.info("Retrieval complete", chunk_count=len(search_result.chunks))

    # ── 2. Prompt building ──────────────────────────────────────────────────
    prompt_builder = PromptBuilder()
    messages = prompt_builder.build_rag_prompt(
        query=request.query,
        chunks=search_result.chunks,
    )
    source_map = prompt_builder.build_source_map(search_result.chunks)

    # ── 3. LLM generation ───────────────────────────────────────────────────
    t1 = time.perf_counter()
    try:
        answer: str = GroqClient().generate_with_retry(messages)
    except Exception as exc:
        log.exception("LLM generation failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM generation error: {exc}",
        ) from exc

    generation_ms = (time.perf_counter() - t1) * 1_000

    # ── 4. Citation verification ────────────────────────────────────────────
    citation_report_obj = None
    try:
        report = CitationVerifier().verify(answer=answer, source_map=source_map)
        citation_report_obj = CitationReport(
            is_grounded=report.is_grounded,
            grounding_score=report.grounding_score,
            invalid_citations=report.invalid_citations,
            overall_confidence=report.overall_confidence,
        )
    except Exception as exc:
        log.warning("Citation verification failed (non-fatal)", error=str(exc))

    # ── 5. Assemble sources list ────────────────────────────────────────────
    sources: list[CitationDetail] = [
        CitationDetail(
            source_key=key,
            source_file=info.get("source_file", ""),
            page_number=info.get("page_number"),
            chunk_id=info.get("chunk_id", ""),
            text_preview=info.get("text", "")[:200],
        )
        for key, info in source_map.items()
    ]

    # ── 6. Debug info ───────────────────────────────────────────────────────
    total_latency_ms = (time.perf_counter() - wall_start) * 1_000
    debug_info = RetrievalDebugInfo(
        candidates_before_rerank=getattr(search_result, "candidates_count", len(search_result.chunks)),
        final_chunks=len(search_result.chunks),
        retrieval_time_ms=round(retrieval_ms, 2),
        total_retrieval_ms=round(retrieval_ms, 2),
    )

    log.info("Query complete", total_latency_ms=round(total_latency_ms, 2), sources=len(sources))

    return QueryResponse(
        answer=answer,
        sources=sources,
        citation_report=citation_report_obj,
        debug=debug_info,
        latency_ms=round(total_latency_ms, 2),
    )
