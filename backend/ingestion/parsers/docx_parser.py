"""
ingestion/parsers/docx_parser.py
=================================
Production-grade DOCX parser built on **python-docx**.

Extraction strategy
-------------------
* **Paragraphs** – iterated in document order.  Paragraphs whose style
  name starts with ``'Heading'`` are prefixed with Markdown-style
  ``## …`` markers so downstream chunkers can identify section boundaries.
* **Tables** – each row is rendered as pipe-separated cells; rows are
  newline-separated.  Tables are inserted at their natural position in the
  document flow.
* **Core properties** – author, created, and modified are read from
  ``doc.core_properties`` when available.

DOCX files have no concept of pages, so ``ParsedDocument.pages`` is
always an empty list.

Dependencies
------------
    pip install python-docx structlog
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Union
from datetime import datetime

import structlog

try:
    import docx
    from docx import Document
    from docx.opc.exceptions import PackageNotFoundError
    from docx.oxml.ns import qn
except ImportError as _err:  # pragma: no cover
    raise ImportError(
        "python-docx is required for DocxParser. "
        "Install it with: pip install python-docx"
    ) from _err

from . import ParsedDocument

logger = structlog.get_logger(__name__)

# Heading style name prefix (case-insensitive check used below)
_HEADING_PREFIX = "heading"

# Markdown heading levels mapped by the numeric suffix in the style name
# e.g. "Heading 1" → "# ", "Heading 2" → "## ", …
_MAX_HEADING_LEVEL = 6


class DocxParser:
    """Parse ``.docx`` files into a :class:`~ingestion.parsers.ParsedDocument`.

    Usage
    -----
    >>> parser = DocxParser()
    >>> doc = parser.parse("/path/to/report.docx")
    >>> print(doc.metadata["author"])
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, file_path: Union[str, Path]) -> ParsedDocument:
        """Extract text, headings and tables from a DOCX file.

        Parameters
        ----------
        file_path:
            Path to the ``.docx`` file.

        Returns
        -------
        ParsedDocument
            Populated document.  On error the ``text`` field is empty and
            ``metadata['error']`` contains a human-readable description.
        """
        file_path = Path(file_path).resolve()
        log = logger.bind(file=str(file_path))
        log.info("docx_parser.parse.start")

        if not file_path.exists():
            log.error("docx_parser.file_not_found")
            return self._empty(file_path, error=f"File not found: {file_path}")

        # ------------------------------------------------------------------ #
        # Open document
        # ------------------------------------------------------------------ #
        try:
            doc = Document(str(file_path))
        except PackageNotFoundError as exc:
            log.error("docx_parser.invalid_package", exc=str(exc))
            return self._empty(
                file_path,
                error=f"Not a valid DOCX package (corrupted or wrong format): {exc}",
            )
        except Exception as exc:
            log.error("docx_parser.open_failed", exc=str(exc))
            return self._empty(file_path, error=f"Failed to open DOCX: {exc}")

        # ------------------------------------------------------------------ #
        # Core properties
        # ------------------------------------------------------------------ #
        author = ""
        created: str = ""
        modified: str = ""
        title = ""

        try:
            props = doc.core_properties
            author = props.author or ""
            title = props.title or ""
            if props.created:
                created = props.created.isoformat() if isinstance(props.created, datetime) else str(props.created)
            if props.modified:
                modified = props.modified.isoformat() if isinstance(props.modified, datetime) else str(props.modified)
        except Exception as exc:
            log.warning("docx_parser.core_properties_error", exc=str(exc))

        # ------------------------------------------------------------------ #
        # Walk document body in order: paragraphs and tables interleaved
        # ------------------------------------------------------------------ #
        body_blocks: list[str] = []

        try:
            body_blocks = self._extract_body_blocks(doc, log)
        except Exception as exc:
            log.error("docx_parser.body_extraction_failed", exc=str(exc))
            return self._empty(file_path, error=f"Body extraction failed: {exc}")

        full_text = "\n\n".join(block for block in body_blocks if block.strip())

        metadata: dict = {
            "filename": file_path.name,
            "filepath": str(file_path),
            "title": title,
            "author": author,
            "created": created,
            "modified": modified,
            "paragraph_count": sum(
                1 for b in body_blocks if not b.startswith("|")
            ),
            "table_count": sum(
                1 for b in body_blocks if b.startswith("|")
            ),
        }

        log.info(
            "docx_parser.parse.done",
            words=len(full_text.split()),
            blocks=len(body_blocks),
        )

        return ParsedDocument(
            text=full_text,
            metadata=metadata,
            pages=[],  # DOCX has no page concept
            source_type="docx",
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_body_blocks(
        self,
        doc: "docx.document.Document",
        log: structlog.BoundLogger,
    ) -> list[str]:
        """Walk the document XML body, yielding text blocks in reading order.

        python-docx exposes ``doc.paragraphs`` and ``doc.tables`` but
        separately; to preserve interleaved order we iterate the raw XML
        body children and dispatch on element type.
        """
        blocks: list[str] = []
        body = doc.element.body

        for child in body.iterchildren():
            tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag

            if tag == "p":
                # ---- Paragraph ------------------------------------------ #
                para = self._para_from_element(doc, child)
                if para is not None:
                    text = self._render_paragraph(para)
                    if text:
                        blocks.append(text)

            elif tag == "tbl":
                # ---- Table ---------------------------------------------- #
                tbl = self._tbl_from_element(doc, child)
                if tbl is not None:
                    rendered = self._render_table(tbl, log)
                    if rendered:
                        blocks.append(rendered)

            # Other element types (sectPr, bookmarkStart, …) are skipped.

        return blocks

    @staticmethod
    def _para_from_element(
        doc: "docx.document.Document",
        element,
    ) -> "docx.text.paragraph.Paragraph | None":
        """Wrap a raw ``<w:p>`` element in a Paragraph proxy object."""
        try:
            from docx.text.paragraph import Paragraph
            return Paragraph(element, doc)
        except Exception:
            return None

    @staticmethod
    def _tbl_from_element(
        doc: "docx.document.Document",
        element,
    ) -> "docx.table.Table | None":
        """Wrap a raw ``<w:tbl>`` element in a Table proxy object."""
        try:
            from docx.table import Table
            return Table(element, doc)
        except Exception:
            return None

    @staticmethod
    def _render_paragraph(para: "docx.text.paragraph.Paragraph") -> str:
        """Render a paragraph to a string, adding heading markers."""
        style_name: str = (para.style.name or "").strip()
        text: str = para.text.strip()

        if not text:
            return ""

        # Detect heading level -------------------------------------------- #
        if style_name.lower().startswith(_HEADING_PREFIX):
            # Parse the level suffix, e.g. "Heading 1" → level 1
            parts = style_name.split()
            level = 2  # default to h2 if no number
            if len(parts) >= 2:
                try:
                    level = int(parts[-1])
                    level = max(1, min(level, _MAX_HEADING_LEVEL))
                except ValueError:
                    level = 2

            prefix = "#" * level
            return f"{prefix} {text}"

        return text

    @staticmethod
    def _render_table(
        tbl: "docx.table.Table",
        log: structlog.BoundLogger,
    ) -> str:
        """Render a DOCX table as Markdown-ish pipe-delimited text.

        Each cell's text is stripped of surrounding whitespace.  Empty
        cells are represented as a single space so the column boundaries
        remain visible.
        """
        rendered_rows: list[str] = []
        try:
            for row in tbl.rows:
                cells = [cell.text.replace("\n", " ").strip() or " " for cell in row.cells]
                rendered_rows.append("| " + " | ".join(cells) + " |")
        except Exception as exc:
            log.warning("docx_parser.table_render_error", exc=str(exc))

        return "\n".join(rendered_rows)

    @staticmethod
    def _empty(file_path: Path, *, error: str = "") -> ParsedDocument:
        return ParsedDocument(
            text="",
            metadata={
                "filename": file_path.name,
                "filepath": str(file_path),
                "error": error,
            },
            pages=[],
            source_type="docx",
        )
