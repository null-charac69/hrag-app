"""
ingestion/parsers/pdf_parser.py
================================
Production-grade PDF parser.

Strategy
--------
1. Attempt text extraction with **PyPDF2** (fast, pure-Python).
2. If the extracted text is suspiciously short (< 200 chars – likely a
   scanned / image-only PDF), fall back to **pdfminer.six** which performs
   a more thorough layout analysis.
3. For encrypted PDFs, log a warning and return an empty ``ParsedDocument``
   rather than raising, so the caller can decide what to do.

Dependencies
------------
    pip install PyPDF2 pdfminer.six structlog
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Union

import structlog

# ---------------------------------------------------------------------------
# Third-party imports – guarded so we surface useful errors at parse time
# rather than at import time.
# ---------------------------------------------------------------------------
try:
    from PyPDF2 import PdfReader
    from PyPDF2.errors import PdfReadError
except ImportError as _err:  # pragma: no cover
    raise ImportError(
        "PyPDF2 is required for PDFParser. Install it with: pip install PyPDF2"
    ) from _err

try:
    from pdfminer.high_level import extract_text as pdfminer_extract_text
    from pdfminer.pdfparser import PDFSyntaxError as PdfMinerSyntaxError
except ImportError as _err:  # pragma: no cover
    raise ImportError(
        "pdfminer.six is required for PDFParser fallback. "
        "Install it with: pip install pdfminer.six"
    ) from _err

from . import ParsedDocument

logger = structlog.get_logger(__name__)

# Minimum character count to consider PyPDF2 extraction successful.
_PYPDF2_MIN_CHARS: int = 200


class PDFParser:
    """Parse PDF files into a :class:`~ingestion.parsers.ParsedDocument`.

    Usage
    -----
    >>> parser = PDFParser()
    >>> doc = parser.parse("/path/to/report.pdf")
    >>> print(doc.word_count())
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, file_path: Union[str, Path]) -> ParsedDocument:
        """Extract text and metadata from a PDF file.

        Parameters
        ----------
        file_path:
            Absolute or relative path to the ``.pdf`` file.

        Returns
        -------
        ParsedDocument
            A fully populated :class:`~ingestion.parsers.ParsedDocument`.
            If the file is encrypted or irrecoverably corrupted an *empty*
            document (``text=''``) is returned; the ``metadata`` dict will
            contain an ``'error'`` key explaining the reason.
        """
        file_path = Path(file_path).resolve()
        log = logger.bind(file=str(file_path))
        log.info("pdf_parser.parse.start")

        if not file_path.exists():
            log.error("pdf_parser.file_not_found")
            return self._empty(
                file_path, error=f"File not found: {file_path}"
            )

        # ------------------------------------------------------------------ #
        # Primary path: PyPDF2
        # ------------------------------------------------------------------ #
        try:
            doc = self._parse_with_pypdf2(file_path, log)
        except Exception as exc:  # broad catch – log & try fallback
            log.warning("pdf_parser.pypdf2_failed", exc=str(exc))
            doc = None

        # ------------------------------------------------------------------ #
        # Fallback: pdfminer.six (handles scanned / complex-layout PDFs)
        # ------------------------------------------------------------------ #
        if doc is None or (doc.is_empty() or len(doc.text) < _PYPDF2_MIN_CHARS):
            log.info(
                "pdf_parser.fallback_to_pdfminer",
                reason="short_text" if (doc is not None) else "pypdf2_error",
            )
            try:
                doc = self._parse_with_pdfminer(file_path, log, existing_meta=doc.metadata if doc else {})
            except Exception as exc:
                log.error("pdf_parser.pdfminer_failed", exc=str(exc))
                return self._empty(file_path, error=f"pdfminer extraction failed: {exc}")

        log.info(
            "pdf_parser.parse.done",
            words=doc.word_count(),
            pages=len(doc.pages),
        )
        return doc

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _parse_with_pypdf2(
        self,
        file_path: Path,
        log: structlog.BoundLogger,
    ) -> ParsedDocument | None:
        """Attempt extraction using PyPDF2.

        Returns
        -------
        ParsedDocument | None
            ``None`` signals a hard failure; an *empty* document signals
            the file was successfully opened but yielded no text.

        Raises
        ------
        PdfReadError
            Re-raised when PyPDF2 cannot parse the file structure at all.
        """
        pages: list[str] = []

        with open(file_path, "rb") as fh:
            try:
                reader = PdfReader(fh, strict=False)
            except PdfReadError as exc:
                log.warning("pdf_parser.pypdf2_read_error", exc=str(exc))
                raise  # bubble up so caller can try fallback

            # ---- Encrypted PDF ------------------------------------------ #
            if reader.is_encrypted:
                # Attempt decryption with an empty password (some PDFs are
                # "owner-password" protected but still readable)
                try:
                    decrypted = reader.decrypt("")
                    if decrypted == 0:  # 0 means wrong password
                        log.warning("pdf_parser.encrypted_pdf_cannot_decrypt")
                        return self._empty(
                            file_path,
                            error="PDF is encrypted and could not be decrypted.",
                        )
                    log.info("pdf_parser.encrypted_pdf_decrypted_with_empty_password")
                except Exception as exc:
                    log.warning("pdf_parser.encrypted_pdf_decrypt_failed", exc=str(exc))
                    return self._empty(
                        file_path,
                        error=f"Encrypted PDF – decryption failed: {exc}",
                    )

            # ---- Page extraction ---------------------------------------- #
            page_count = len(reader.pages)
            for idx, page in enumerate(reader.pages):
                try:
                    page_text = page.extract_text() or ""
                except Exception as exc:
                    log.warning(
                        "pdf_parser.page_extraction_failed",
                        page_index=idx,
                        exc=str(exc),
                    )
                    page_text = ""
                pages.append(page_text)

            full_text = "\n\n".join(pages)

            # ---- Metadata ----------------------------------------------- #
            raw_meta = reader.metadata or {}
            title = (
                raw_meta.get("/Title")
                or raw_meta.get("Title")
                or ""
            )
            author = (
                raw_meta.get("/Author")
                or raw_meta.get("Author")
                or ""
            )

        metadata: dict = {
            "filename": file_path.name,
            "filepath": str(file_path),
            "page_count": page_count,
            "title": title,
            "author": author,
            "parser": "pypdf2",
        }

        return ParsedDocument(
            text=full_text,
            metadata=metadata,
            pages=pages,
            source_type="pdf",
        )

    def _parse_with_pdfminer(
        self,
        file_path: Path,
        log: structlog.BoundLogger,
        existing_meta: dict | None = None,
    ) -> ParsedDocument:
        """Extract text using pdfminer.six.

        pdfminer performs a proper PDF layout analysis and handles complex
        cases such as multi-column layouts and scanned-with-OCR documents.
        It does not provide per-page objects directly through the high-level
        API, so we read page-by-page via the lower-level API.
        """
        from pdfminer.high_level import extract_pages
        from pdfminer.layout import LTTextContainer

        pages: list[str] = []

        try:
            for page_layout in extract_pages(str(file_path)):
                page_text_parts: list[str] = []
                for element in page_layout:
                    if isinstance(element, LTTextContainer):
                        page_text_parts.append(element.get_text())
                pages.append("".join(page_text_parts))
        except PdfMinerSyntaxError as exc:
            log.error("pdf_parser.pdfminer_syntax_error", exc=str(exc))
            raise

        full_text = "\n\n".join(pages)

        meta = dict(existing_meta or {})
        meta.update(
            {
                "filename": file_path.name,
                "filepath": str(file_path),
                "page_count": len(pages),
                "parser": "pdfminer",
            }
        )

        return ParsedDocument(
            text=full_text,
            metadata=meta,
            pages=pages,
            source_type="pdf",
        )

    @staticmethod
    def _empty(file_path: Path, *, error: str = "") -> ParsedDocument:
        """Return an empty ParsedDocument annotated with the error reason."""
        return ParsedDocument(
            text="",
            metadata={
                "filename": file_path.name,
                "filepath": str(file_path),
                "error": error,
                "page_count": 0,
            },
            pages=[],
            source_type="pdf",
        )
