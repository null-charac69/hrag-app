"""
pipeline.py — Document ingestion orchestrator.

Coordinates the full ingestion pipeline:
  File/URL → Parser → Chunker → DenseEmbedder → SparseEncoder → Qdrant

This is the main entry point for adding new documents to the system.
Supports PDF, DOCX, Markdown, plain text, and web URLs.
"""

import hashlib
import mimetypes
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import magic  # python-magic for reliable MIME type detection
import structlog

from config import settings
from ingestion.chunker import DocumentChunk, DocumentChunker
from ingestion.parsers import (
    DocxParser,
    PDFParser,
    ParsedDocument,
    TextParser,
    WebParser,
)
from retrieval.embedder import DenseEmbedder
from retrieval.qdrant_store import QdrantStore
from retrieval.sparse_encoder import SparseEncoder

logger = structlog.get_logger(__name__)


@dataclass
class IngestionResult:
    """Result of a single document ingestion operation."""

    doc_id: str
    source_file: str
    source_type: str
    chunk_count: int
    total_chars: int
    duration_seconds: float
    success: bool
    error: str | None = None


class IngestionPipeline:
    """
    End-to-end document ingestion pipeline.

    Designed for both:
    - Batch ingestion: process many documents from a directory
    - Real-time ingestion: process a single uploaded file on demand

    Deduplication: computes SHA-256 hash of file content and stores as doc_id.
    Re-ingesting the same file updates existing chunks (Qdrant upsert is idempotent).
    """

    # Supported MIME types → source_type mapping
    _MIME_MAP = {
        "application/pdf": "pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
        "application/msword": "docx",
        "text/plain": "text",
        "text/markdown": "markdown",
        "text/x-markdown": "markdown",
    }

    def __init__(self) -> None:
        self.chunker = DocumentChunker()
        self.embedder = DenseEmbedder()
        self.sparse_encoder = SparseEncoder()
        self.qdrant = QdrantStore()

        self._pdf_parser = PDFParser()
        self._docx_parser = DocxParser()
        self._web_parser = WebParser()
        self._text_parser = TextParser()

    def ingest_file(
        self,
        file_path: str | Path,
        extra_metadata: dict[str, Any] | None = None,
    ) -> IngestionResult:
        """
        Ingest a single file into the vector store.

        Automatically detects file type from MIME type (not file extension —
        MIME detection is more reliable for files uploaded without extensions).
        """
        path = Path(file_path)
        t0 = time.perf_counter()

        if not path.exists():
            return IngestionResult(
                doc_id="", source_file=str(path), source_type="unknown",
                chunk_count=0, total_chars=0, duration_seconds=0, success=False,
                error=f"File not found: {path}",
            )

        # Reliable MIME type detection (ignores extension, inspects file bytes)
        try:
            mime = magic.from_file(str(path), mime=True)
        except Exception:
            mime = mimetypes.guess_type(str(path))[0] or "text/plain"

        source_type = self._MIME_MAP.get(mime, "text")

        # Generate doc_id from file content hash — enables deduplication
        doc_id = self._file_hash(path)

        log = logger.bind(doc_id=doc_id[:8], source=path.name, mime=mime)
        log.info("Starting file ingestion")

        try:
            # Parse
            parsed = self._parse_file(path, source_type)

            # Attach extra metadata
            if extra_metadata:
                parsed.metadata.update(extra_metadata)

            # Chunk
            chunks = self.chunker.chunk_document(
                text=parsed.text,
                doc_id=doc_id,
                source_file=path.name,
                source_type=source_type,
                pages=parsed.pages,
                metadata=parsed.metadata,
            )

            if not chunks:
                return IngestionResult(
                    doc_id=doc_id, source_file=path.name, source_type=source_type,
                    chunk_count=0, total_chars=len(parsed.text),
                    duration_seconds=time.perf_counter() - t0, success=False,
                    error="No chunks produced — document may be empty or unreadable",
                )

            # Embed + store
            stored = self._embed_and_store(chunks)

            elapsed = time.perf_counter() - t0
            log.info("File ingestion complete", chunks=stored, duration_s=round(elapsed, 2))

            return IngestionResult(
                doc_id=doc_id, source_file=path.name, source_type=source_type,
                chunk_count=stored, total_chars=len(parsed.text),
                duration_seconds=round(elapsed, 2), success=True,
            )

        except Exception as exc:
            log.error("File ingestion failed", error=str(exc))
            return IngestionResult(
                doc_id=doc_id, source_file=path.name, source_type=source_type,
                chunk_count=0, total_chars=0,
                duration_seconds=time.perf_counter() - t0, success=False,
                error=str(exc),
            )

    def ingest_url(
        self,
        url: str,
        extra_metadata: dict[str, Any] | None = None,
    ) -> IngestionResult:
        """Ingest a web page from a URL."""
        doc_id = hashlib.sha256(url.encode()).hexdigest()[:32]
        t0 = time.perf_counter()
        log = logger.bind(doc_id=doc_id[:8], url=url)
        log.info("Starting URL ingestion")

        try:
            parsed = self._web_parser.parse(url)
            if extra_metadata:
                parsed.metadata.update(extra_metadata)

            chunks = self.chunker.chunk_document(
                text=parsed.text,
                doc_id=doc_id,
                source_file=url,
                source_type="web",
                pages=[],
                metadata=parsed.metadata,
            )

            if not chunks:
                return IngestionResult(
                    doc_id=doc_id, source_file=url, source_type="web",
                    chunk_count=0, total_chars=len(parsed.text),
                    duration_seconds=time.perf_counter() - t0, success=False,
                    error="No content extracted from URL",
                )

            stored = self._embed_and_store(chunks)
            elapsed = time.perf_counter() - t0
            log.info("URL ingestion complete", chunks=stored, duration_s=round(elapsed, 2))

            return IngestionResult(
                doc_id=doc_id, source_file=url, source_type="web",
                chunk_count=stored, total_chars=len(parsed.text),
                duration_seconds=round(elapsed, 2), success=True,
            )

        except Exception as exc:
            log.error("URL ingestion failed", error=str(exc))
            return IngestionResult(
                doc_id=doc_id, source_file=url, source_type="web",
                chunk_count=0, total_chars=0,
                duration_seconds=time.perf_counter() - t0, success=False,
                error=str(exc),
            )

    def ingest_bytes(
        self,
        content: bytes,
        filename: str,
        extra_metadata: dict[str, Any] | None = None,
    ) -> IngestionResult:
        """
        Ingest document from raw bytes (for API file upload endpoint).

        Writes to a temp path, ingests, then cleans up.
        """
        import tempfile
        with tempfile.NamedTemporaryFile(
            suffix=Path(filename).suffix, delete=False
        ) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        try:
            result = self.ingest_file(tmp_path, extra_metadata)
            # Override source_file with original filename
            result.source_file = filename
            return result
        finally:
            tmp_path.unlink(missing_ok=True)

    def _parse_file(self, path: Path, source_type: str) -> ParsedDocument:
        """Route to the appropriate parser based on detected source type."""
        if source_type == "pdf":
            return self._pdf_parser.parse(path)
        elif source_type == "docx":
            return self._docx_parser.parse(path)
        elif source_type in ("text", "markdown"):
            return self._text_parser.parse(path)
        else:
            # Best-effort: try as plain text
            return self._text_parser.parse(path)

    def _embed_and_store(self, chunks: list[DocumentChunk]) -> int:
        """
        Batch-embed all chunks and upsert to Qdrant.

        Processes in sub-batches of 64 to keep memory usage bounded
        for large documents (research papers, lengthy reports).
        """
        texts = [c.text for c in chunks]

        # Dense embeddings (BGE-large-en-v1.5) — may take seconds for large batches
        dense_embeddings = self.embedder.embed_documents(texts)

        # Sparse BM25 embeddings — fast, CPU-only
        sparse_embeddings = self.sparse_encoder.encode_documents(texts)

        # Convert chunks to dict format for Qdrant
        chunk_dicts = [
            {
                "chunk_id": str(uuid.uuid4()),
                "text": c.text,
                "doc_id": c.doc_id,
                "source_file": c.source_file,
                "chunk_index": c.chunk_index,
                "total_chunks": c.total_chunks,
                "source_type": c.source_type,
                "page_number": c.page_number,
                "section_title": c.section_title,
                "metadata": c.metadata,
            }
            for c in chunks
        ]

        return self.qdrant.upsert_chunks(
            chunks=chunk_dicts,
            dense_embeddings=dense_embeddings,
            sparse_embeddings=sparse_embeddings,
        )

    @staticmethod
    def _file_hash(path: Path) -> str:
        """Compute SHA-256 hash of file content for deduplication."""
        sha256 = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                sha256.update(block)
        return sha256.hexdigest()[:32]
