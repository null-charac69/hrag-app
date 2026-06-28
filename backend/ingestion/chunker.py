"""
chunker.py — Document chunking using LangChain's RecursiveCharacterTextSplitter.

Chunking is one of the most impactful design decisions in a RAG pipeline.
The choice of strategy, chunk size, and overlap directly determines retrieval quality.

Strategy: RecursiveCharacterTextSplitter
  Tries to split on \\n\\n first (paragraphs), then \\n (lines), then sentences,
  then words, then characters. This produces semantically coherent chunks
  that respect natural text boundaries.

Chunk size: 512 characters (≈ 400-500 tokens for English text)
  Matches BGE-large-en-v1.5's 512 token context window.
  Industry sweet spot: enough context for the LLM, not so much that retrieval
  noise drowns out relevant content.

Chunk overlap: 64 characters (12.5%)
  Prevents information loss at chunk boundaries. A fact split across two chunks
  can still be retrieved via either chunk. 10-20% overlap is the standard range.

Alternatives considered:
- Semantic chunking (LlamaIndex SemanticSplitterNodeParser): splits at topic
  boundaries detected via embedding similarity spikes. Better for heterogeneous
  documents but requires embedding every sentence during ingestion — 5-10x slower.
- Late chunking (JinaAI): embeds full document, then chunks token-level embeddings.
  Preserves cross-chunk context. Experimental as of 2024, model-dependent.
- Fixed-size: Simple but cuts mid-sentence. Avoid in production.
"""

import re
from dataclasses import dataclass, field
from typing import Any

import structlog
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings

logger = structlog.get_logger(__name__)


@dataclass
class DocumentChunk:
    """
    A single chunk of text ready for embedding and storage.

    Every field here becomes a Qdrant payload field, enabling
    metadata-based filtering at retrieval time.
    """

    text: str
    doc_id: str
    source_file: str
    chunk_index: int
    total_chunks: int
    source_type: str  # 'pdf' | 'docx' | 'web' | 'text' | 'markdown'
    page_number: int | None = None
    section_title: str | None = None
    char_start: int | None = None
    char_end: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class DocumentChunker:
    """
    Splits parsed documents into overlapping text chunks.

    Handles the special case of page-aware splitting for PDFs:
    if pages are available, each page is chunked independently to
    preserve page number metadata per chunk.
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        # Primary splitter: respects natural language boundaries
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=[
                "\n\n",    # Paragraph break (highest priority)
                "\n",      # Line break
                ". ",      # Sentence end
                "! ",      # Sentence end
                "? ",      # Sentence end
                "; ",      # Clause boundary
                ", ",      # Sub-clause boundary
                " ",       # Word boundary
                "",        # Character (last resort)
            ],
            length_function=len,
            is_separator_regex=False,
            keep_separator=False,
        )

    def chunk_document(
        self,
        text: str,
        doc_id: str,
        source_file: str,
        source_type: str,
        pages: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> list[DocumentChunk]:
        """
        Split a parsed document into chunks.

        If pages are provided (e.g., from a PDF), each page is chunked
        independently to maintain accurate page number attribution.
        This is critical for citations: users expect "page 5" to be correct.

        Args:
            text: Full document text (used when pages is None/empty)
            doc_id: Unique document identifier
            source_file: Original filename or URL
            source_type: 'pdf' | 'docx' | 'web' | 'text' | 'markdown'
            pages: Optional list of per-page text strings (for PDFs)
            metadata: Additional metadata to attach to every chunk

        Returns:
            List of DocumentChunk objects, each ready for embedding
        """
        meta = metadata or {}
        chunks: list[DocumentChunk] = []

        if pages and len(pages) > 1:
            # Page-aware chunking: chunk each page independently
            # Preserves exact page number per chunk
            chunk_counter = 0
            for page_num, page_text in enumerate(pages, start=1):
                page_text = self._clean_text(page_text)
                if not page_text.strip():
                    continue  # Skip blank pages

                page_chunks = self._splitter.split_text(page_text)

                for chunk_text in page_chunks:
                    if not chunk_text.strip():
                        continue
                    chunks.append(
                        DocumentChunk(
                            text=chunk_text.strip(),
                            doc_id=doc_id,
                            source_file=source_file,
                            chunk_index=chunk_counter,
                            total_chunks=-1,  # Will be updated below
                            source_type=source_type,
                            page_number=page_num,
                            metadata=meta,
                        )
                    )
                    chunk_counter += 1
        else:
            # Full-document chunking (web, docx, markdown, plain text)
            clean_text = self._clean_text(text)
            raw_chunks = self._splitter.split_text(clean_text)

            for i, chunk_text in enumerate(raw_chunks):
                if not chunk_text.strip():
                    continue
                chunks.append(
                    DocumentChunk(
                        text=chunk_text.strip(),
                        doc_id=doc_id,
                        source_file=source_file,
                        chunk_index=i,
                        total_chunks=-1,
                        source_type=source_type,
                        page_number=None,
                        metadata=meta,
                    )
                )

        # Fix total_chunks count now that we know it
        total = len(chunks)
        for chunk in chunks:
            chunk.total_chunks = total

        logger.info(
            "Document chunked",
            doc_id=doc_id,
            source_file=source_file,
            total_chunks=total,
            avg_chunk_len=round(
                sum(len(c.text) for c in chunks) / max(total, 1), 0
            ),
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        return chunks

    @staticmethod
    def _clean_text(text: str) -> str:
        """
        Normalize whitespace and remove common PDF/OCR artifacts.

        Common issues in extracted text:
        - Multiple consecutive blank lines (from page breaks)
        - Excessive whitespace from column-based PDF layouts
        - Page numbers isolated on their own lines
        - Hyphenated words across line breaks
        """
        # Merge hyphenated line breaks (word- \\ncontinuation → wordcontinuation)
        text = re.sub(r"-\n([a-z])", r"\1", text)
        # Normalize multiple blank lines to double newline
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Remove lone page numbers (e.g., "\\n42\\n")
        text = re.sub(r"\n\s*\d+\s*\n", "\n", text)
        # Collapse multiple spaces
        text = re.sub(r"[ \t]{2,}", " ", text)
        return text.strip()
