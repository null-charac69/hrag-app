"""
Chat API Routes
===============
Multi-turn conversational RAG endpoints backed by persistent session history.

Each chat session stores the full conversation turn list so that the LLM can
be prompted with prior context, enabling coherent follow-up questions.

Session lifecycle
-----------------
POST /chat           — start or continue a session
GET  /chat/sessions  — list all active sessions
GET  /chat/sessions/{id}/history  — fetch turn history for a session
DELETE /chat/sessions/{id}        — purge a session
"""

from __future__ import annotations

import time

import structlog
from fastapi import APIRouter, HTTPException, status

from api.models import (
    ChatRequest,
    ChatResponse,
    CitationDetail,
    CitationReport,
    HistoryMessage,
    SessionInfo,
)
from config import settings
from conversation.session_manager import SessionManager
from generation.citation_verifier import CitationVerifier
from generation.groq_client import GroqClient
from generation.prompt_builder import PromptBuilder
from retrieval.hybrid_search import HybridSearchPipeline

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post(
    "",
    response_model=ChatResponse,
    summary="Multi-turn RAG chat",
    description=(
        "Send a message within a conversational RAG session. "
        "If `session_id` is omitted a new session is created automatically. "
        "Previous turns are injected into the LLM prompt so follow-up questions "
        "resolve correctly against prior context."
    ),
)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Continue (or start) a multi-turn RAG conversation.

    **Parameters**
    - **query**: The user's latest message.
    - **session_id**: Optional existing session UUID. Omit to create a new session.
    - **top_k**: Chunks to surface after reranking (default 10).

    **Errors**
    - `404 Not Found` — no relevant chunks retrieved.
    - `502 Bad Gateway` — LLM generation failure after retries.
    - `500 Internal Server Error` — unexpected pipeline failure.
    """
    log = logger.bind(session_id=request.session_id, query=request.query[:80])
    log.info("Received chat request")
    wall_start = time.perf_counter()

    session_mgr = SessionManager()

    # ── 1. Session bootstrap ────────────────────────────────────────────────
    if request.session_id is None:
        session_id = await session_mgr.create_session()
        log.info("Created new chat session", session_id=session_id)
    else:
        session_id = request.session_id
        # Validate the session exists by trying to fetch its history
        # (graceful — session_manager returns [] for unknown sessions)

    # ── 2. History fetch ────────────────────────────────────────────────────
    try:
        max_turns = getattr(settings, "max_history_turns", 10)
        history = await session_mgr.get_history(
            session_id=session_id,
            limit=max_turns,
        )
    except Exception as exc:
        log.exception("Failed to fetch session history", error=str(exc))
        history = []

    log.info("History fetched", turn_count=len(history))

    # ── 3. Hybrid search ────────────────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        search_result = await HybridSearchPipeline().search(
            query=request.query,
            top_k_rerank=request.top_k,
        )
    except Exception as exc:
        log.exception("Hybrid search failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retrieval error: {exc}",
        ) from exc

    retrieval_ms = (time.perf_counter() - t0) * 1_000

    if not search_result.chunks:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No relevant documents found. Upload documents first or try rephrasing your question.",
        )

    # ── 4. History-aware prompt building ────────────────────────────────────
    prompt_builder = PromptBuilder()
    messages = prompt_builder.build_rag_prompt(
        query=request.query,
        chunks=search_result.chunks,
        history=history,
    )
    source_map = prompt_builder.build_source_map(search_result.chunks)

    # ── 5. LLM generation ───────────────────────────────────────────────────
    try:
        answer: str = GroqClient().generate_with_retry(messages)
    except Exception as exc:
        log.exception("LLM generation failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM generation error: {exc}",
        ) from exc

    # ── 6. Citation verification ────────────────────────────────────────────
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

    # ── 7. Persist turn ─────────────────────────────────────────────────────
    try:
        await session_mgr.add_message(
            session_id=session_id,
            role="user",
            content=request.query,
        )
        await session_mgr.add_message(
            session_id=session_id,
            role="assistant",
            content=answer,
            citations=[s.source_key for s in
                       [CitationDetail(
                           source_key=k,
                           source_file=v.get("source_file",""),
                           chunk_id=v.get("chunk_id",""),
                           text_preview=v.get("text","")[:100],
                       ) for k, v in source_map.items()]
                       ] if source_map else None,
        )
    except Exception as exc:
        log.warning("Failed to persist chat turn (non-fatal)", error=str(exc))

    # ── 8. Build response ───────────────────────────────────────────────────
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

    total_ms = (time.perf_counter() - wall_start) * 1_000
    log.info("Chat turn complete", session_id=session_id, latency_ms=round(total_ms, 2))

    return ChatResponse(
        session_id=session_id,
        answer=answer,
        sources=sources,
        citation_report=citation_report_obj,
        latency_ms=round(total_ms, 2),
    )


@router.get(
    "/sessions",
    response_model=list[SessionInfo],
    summary="List all chat sessions",
)
async def list_sessions() -> list[SessionInfo]:
    """Return metadata for all active chat sessions."""
    try:
        raw_sessions = await SessionManager().list_sessions()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Session store error: {exc}",
        ) from exc

    return [
        SessionInfo(
            session_id=s.get("session_id", ""),
            message_count=s.get("message_count", 0),
            last_active=s.get("last_active"),
            created_at=s.get("created_at"),
        )
        for s in raw_sessions
    ]


@router.get(
    "/sessions/{session_id}/history",
    response_model=list[HistoryMessage],
    summary="Retrieve session message history",
)
async def get_session_history(session_id: str) -> list[HistoryMessage]:
    """Fetch all turns stored for the given session."""
    try:
        raw_history = await SessionManager().get_history(
            session_id=session_id,
            limit=None,  # full history
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Session store error: {exc}",
        ) from exc

    return [
        HistoryMessage(
            role=msg.get("role", ""),
            content=msg.get("content", ""),
        )
        for msg in raw_history
    ]


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a chat session",
)
async def delete_session(session_id: str) -> None:
    """Permanently deletes the session and all associated message history."""
    try:
        await SessionManager().delete_session(session_id)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Session store error: {exc}",
        ) from exc
