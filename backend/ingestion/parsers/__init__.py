"""
ingestion/parsers/__init__.py
=============================
Public API for the parsers sub-package.

Exports
-------
- ParsedDocument  : canonical data-transfer object returned by every parser
- PDFParser       : parser for PDF files
- DocxParser      : parser for DOCX files
- WebParser       : parser for web URLs
- TextParser      : parser for plain-text / Markdown files
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Canonical output dataclass
# ---------------------------------------------------------------------------


@dataclass
class ParsedDocument:
    """Normalised representation of a parsed document.

    Attributes
    ----------
    text:
        Full extracted text, ready for downstream chunking.
    metadata:
        Arbitrary source-level key/value pairs (filename, url, author, …).
    pages:
        Per-page (PDF) or per-section (structured docs) text strings.
        Empty list for formats that have no natural page boundary (DOCX, web).
    source_type:
        One of ``'pdf'``, ``'docx'``, ``'web'``, ``'text'``, ``'markdown'``.
    """

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    pages: list[str] = field(default_factory=list)
    source_type: str = "text"

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def is_empty(self) -> bool:
        """Return *True* when no meaningful text was extracted."""
        return not self.text or not self.text.strip()

    def word_count(self) -> int:
        """Approximate word count of the full text."""
        return len(self.text.split())

    def __repr__(self) -> str:  # pragma: no cover
        preview = self.text[:80].replace("\n", " ")
        return (
            f"ParsedDocument(source_type={self.source_type!r}, "
            f"words={self.word_count()}, "
            f"pages={len(self.pages)}, "
            f"preview={preview!r})"
        )


# ---------------------------------------------------------------------------
# Parser re-exports  (imported lazily to keep startup fast when only a
# subset of parsers is needed, but exposed at package level for convenience)
# ---------------------------------------------------------------------------

from .pdf_parser import PDFParser  # noqa: E402
from .docx_parser import DocxParser  # noqa: E402
from .web_parser import WebParser  # noqa: E402
from .text_parser import TextParser  # noqa: E402

__all__ = [
    "ParsedDocument",
    "PDFParser",
    "DocxParser",
    "WebParser",
    "TextParser",
]
