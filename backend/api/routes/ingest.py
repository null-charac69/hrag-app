"""
Ingestion API Routes
====================
Endpoints for document ingestion into the Hybrid RAG pipeline.

Supported ingestion modes:
  - File upload  (PDF, DOCX, TXT, MD) via multipart/form-data
  - URL scraping via JSON body

Document management:
  - List all ingested documents
  - Delete a document by ID
"""

from __future__ import annotations

import asyncio
import json
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from api.models import DocumentInfo, IngestionResponse, URLIngestRequest
from ingestion.pipeline import IngestionPipeline
from retrieval.qdrant_store import QdrantStore

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/ingest", tags=["Ingestion"])

MAX_FILE_SIZE_BYTES: int = 50 * 1024 * 1024  # 50 MB
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt", ".md"})


def get_pipeline() -> IngestionPipeline:
    return IngestionPipeline()


def get_store() -> QdrantStore:
    return QdrantStore()


@router.post(
    "/file",
    response_model=IngestionResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Ingest a document file",
    description=(
        "Upload a document file (PDF, DOCX, TXT, or MD) for ingestion into the "
        "vector store. Files larger than 50 MB are rejected (HTTP 413). "
        "Unsupported file types are rejected with HTTP 415."
    ),
)
async def ingest_file(
    file: Annotated[UploadFile, File(description="Document file to ingest (PDF/DOCX/TXT/MD)")],
    metadata: Annotated[
        str | None,
        Form(description="Optional JSON string with arbitrary metadata"),
    ] = None,
    pipeline: IngestionPipeline = Depends(get_pipeline),
) -> IngestionResponse:
    """Ingest a file into the Hybrid RAG pipeline."""
    filename: str = file.filename or "upload"

    # Extension validation
    suffix = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"File extension '{suffix}' not supported. Accepted: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    content = await file.read()

    # Size validation
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File size {len(content):,} bytes exceeds the 50 MB limit.",
        )

    # Parse optional metadata
    extra_metadata: dict | None = None
    if metadata:
        try:
            extra_metadata = json.loads(metadata)
            if not isinstance(extra_metadata, dict):
                raise ValueError("metadata must be a JSON object")
        except (json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid metadata JSON: {exc}",
            ) from exc

    logger.info("Starting file ingestion", filename=filename, size_bytes=len(content))

    try:
        # Run the sync ingestion pipeline in a thread pool to not block the event loop
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: pipeline.ingest_bytes(content, filename, extra_metadata),
        )
    except Exception as exc:
        logger.exception("File ingestion failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion pipeline error: {exc}",
        ) from exc

    return IngestionResponse(
        doc_id=result.doc_id,
        source_file=result.source_file,
        source_type=result.source_type,
        chunk_count=result.chunk_count,
        total_chars=result.total_chars,
        duration_seconds=result.duration_seconds,
        success=result.success,
        error=result.error,
    )


@router.post(
    "/url",
    response_model=IngestionResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Ingest content from a URL",
)
async def ingest_url(
    request: URLIngestRequest,
    pipeline: IngestionPipeline = Depends(get_pipeline),
) -> IngestionResponse:
    """Scrape and ingest the textual content of the given URL."""
    logger.info("Starting URL ingestion", url=request.url)

    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: pipeline.ingest_url(request.url, request.metadata or None),
        )
    except Exception as exc:
        logger.exception("URL ingestion failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion pipeline error: {exc}",
        ) from exc

    return IngestionResponse(
        doc_id=result.doc_id,
        source_file=result.source_file,
        source_type=result.source_type,
        chunk_count=result.chunk_count,
        total_chars=result.total_chars,
        duration_seconds=result.duration_seconds,
        success=result.success,
        error=result.error,
    )


@router.get(
    "/documents",
    response_model=list[DocumentInfo],
    summary="List all ingested documents",
)
async def list_documents(
    store: QdrantStore = Depends(get_store),
) -> list[DocumentInfo]:
    """Return metadata for every document currently stored in the vector store."""
    try:
        # list_documents is synchronous — run in executor
        loop = asyncio.get_event_loop()
        documents = await loop.run_in_executor(None, store.list_documents)
    except Exception as exc:
        logger.exception("Failed to list documents", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Store error: {exc}",
        ) from exc

    return [
        DocumentInfo(
            doc_id=d.get("doc_id", ""),
            source_file=d.get("source_file", ""),
            chunk_count=d.get("chunk_count", 0),
        )
        for d in documents
    ]


@router.delete(
    "/documents/{doc_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document by ID",
)
async def delete_document(
    doc_id: str,
    store: QdrantStore = Depends(get_store),
) -> None:
    """Permanently removes all chunks associated with the given document ID."""
    try:
        loop = asyncio.get_event_loop()
        deleted: bool = await loop.run_in_executor(
            None,
            lambda: store.delete_document(doc_id),
        )
    except Exception as exc:
        logger.exception("Failed to delete document", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Store error: {exc}",
        ) from exc

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found.",
        )
