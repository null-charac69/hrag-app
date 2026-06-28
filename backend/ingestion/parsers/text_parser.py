"""
ingestion/parsers/text_parser.py
=================================
Parser for plain-text and Markdown files.

Detection logic
---------------
A file is heuristically classified as **Markdown** when its content matches
any of the following patterns:

* ATX-style headings: ``# Title``, ``## Sub-title``
* Bold / italic markers: ``**bold**``, ``*italic*``, ``__bold__``
* Fenced code blocks: opening ` ``` ` marker
* Unordered lists: lines starting with ``- `` or ``* ``
* Links or images: ``[text](url)`` or ``![alt](url)``
* Horizontal rules: ``---`` or ``***``

If Markdown, the raw content is preserved as-is (Markdown *is* the
canonical text representation for downstream chunkers); the headings are
additionally extracted into ``metadata['section_titles']`` for navigation.

Dependencies
------------
    pip install structlog
    # markdownify is optional – only needed if you want HTML→Markdown conversion.
    # This module does not convert Markdown→plain-text; it keeps the original
    # Markdown so chunkers can use the structure.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Union

import structlog

from . import ParsedDocument

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Markdown detection patterns
# ---------------------------------------------------------------------------

_MD_PATTERNS: list[re.Pattern] = [
    re.compile(r"^#{1,6}\s+\S", re.MULTILINE),          # ATX headings
    re.compile(r"\*\*[^*]+\*\*"),                         # bold **…**
    re.compile(r"__[^_]+__"),                             # bold __…__
    re.compile(r"^\s{0,3}```", re.MULTILINE),             # fenced code block
    re.compile(r"^\s*[-*]\s+\S", re.MULTILINE),           # unordered list items
    re.compile(r"\[.+?\]\(.+?\)"),                        # Markdown links/images
    re.compile(r"^---+\s*$", re.MULTILINE),               # horizontal rule ---
    re.compile(r"^\*\*\*+\s*$", re.MULTILINE),            # horizontal rule ***
]

# Minimum number of patterns that must match to declare Markdown
_MD_MATCH_THRESHOLD = 2

# Regex to extract ATX-style headings from Markdown content
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)", re.MULTILINE)

# Encodings to attempt when reading the file
_ENCODINGS = ("utf-8", "latin-1")


class TextParser:
    """Parse plain-text or Markdown files into a :class:`~ingestion.parsers.ParsedDocument`.

    The parser auto-detects whether the content is Markdown and sets
    ``source_type`` accordingly.

    Usage
    -----
    >>> parser = TextParser()
    >>> doc = parser.parse("/path/to/README.md")
    >>> print(doc.source_type)   # 'markdown' or 'text'
    >>> print(doc.metadata["section_titles"])
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, file_path: Union[str, Path]) -> ParsedDocument:
        """Read and parse a plain-text or Markdown file.

        Parameters
        ----------
        file_path:
            Path to the ``.txt``, ``.md``, or similar file.

        Returns
        -------
        ParsedDocument
            Populated document.  On error the ``text`` field is empty and
            ``metadata['error']`` describes what went wrong.
        """
        file_path = Path(file_path).resolve()
        log = logger.bind(file=str(file_path))
        log.info("text_parser.parse.start")

        if not file_path.exists():
            log.error("text_parser.file_not_found")
            return self._empty(file_path, error=f"File not found: {file_path}")

        # ------------------------------------------------------------------ #
        # Read file with encoding fallback
        # ------------------------------------------------------------------ #
        raw_text: str = ""
        used_encoding: str = ""

        for encoding in _ENCODINGS:
            try:
                raw_text = file_path.read_text(encoding=encoding)
                used_encoding = encoding
                break
            except UnicodeDecodeError:
                log.warning(
                    "text_parser.encoding_fallback",
                    tried=encoding,
                )
            except OSError as exc:
                log.error("text_parser.read_error", exc=str(exc))
                return self._empty(file_path, error=f"Cannot read file: {exc}")

        if not used_encoding:
            log.error("text_parser.encoding_detection_failed")
            return self._empty(
                file_path,
                error="Could not decode file with UTF-8 or Latin-1 encoding.",
            )

        log.debug("text_parser.file_read", encoding=used_encoding, chars=len(raw_text))

        # ------------------------------------------------------------------ #
        # Detect format
        # ------------------------------------------------------------------ #
        is_markdown = self._detect_markdown(raw_text)

        if is_markdown:
            source_type = "markdown"
            log.info("text_parser.format_detected", format="markdown")
        else:
            source_type = "text"
            log.info("text_parser.format_detected", format="plain_text")

        # ------------------------------------------------------------------ #
        # Extract section titles from Markdown headings
        # ------------------------------------------------------------------ #
        section_titles: list[str] = []
        if is_markdown:
            section_titles = _HEADING_RE.findall(raw_text)
            # Clean any trailing punctuation / markup from titles
            section_titles = [t.strip().rstrip("#").strip() for t in section_titles]

        # ------------------------------------------------------------------ #
        # Build metadata
        # ------------------------------------------------------------------ #
        metadata: dict = {
            "filename": file_path.name,
            "filepath": str(file_path),
            "encoding": used_encoding,
            "detected_type": source_type,
            "section_titles": section_titles,
            "file_size_bytes": file_path.stat().st_size,
        }

        log.info(
            "text_parser.parse.done",
            words=len(raw_text.split()),
            headings=len(section_titles),
            source_type=source_type,
        )

        return ParsedDocument(
            text=raw_text,
            metadata=metadata,
            pages=[],
            source_type=source_type,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_markdown(text: str) -> bool:
        """Return *True* when *text* exhibits enough Markdown patterns.

        The heuristic counts how many distinct Markdown patterns match and
        declares the content Markdown when at least
        ``_MD_MATCH_THRESHOLD`` of them are found.  This tolerates the
        common case of plain-text files that happen to contain a single
        asterisk or hash character.
        """
        if not text:
            return False

        match_count = sum(1 for pattern in _MD_PATTERNS if pattern.search(text))
        return match_count >= _MD_MATCH_THRESHOLD

    @staticmethod
    def _empty(file_path: Path, *, error: str = "") -> ParsedDocument:
        return ParsedDocument(
            text="",
            metadata={
                "filename": file_path.name,
                "filepath": str(file_path),
                "error": error,
                "section_titles": [],
            },
            pages=[],
            source_type="text",
        )
