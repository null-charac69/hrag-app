"""
ingestion/parsers/web_parser.py
================================
Production-grade web URL parser.

Extraction strategy
-------------------
1. **trafilatura** (primary) – purpose-built for article/document extraction;
   filters boilerplate, navigation, ads, and comments automatically.
2. **requests + BeautifulSoup** (fallback) – raw ``<body>`` text extraction
   used when trafilatura returns nothing (e.g., JavaScript-heavy SPAs that
   serve meaningful HTML in the initial response, or pages trafilatura
   considers non-article content).

Rate limiting
-------------
A random sleep of 0.5–1.5 seconds is inserted before every fetch to be a
polite HTTP citizen and to avoid triggering server-side rate limits.

Dependencies
------------
    pip install trafilatura requests beautifulsoup4 structlog
"""

from __future__ import annotations

import random
import time
from urllib.parse import urlparse

import structlog

try:
    import trafilatura
    from trafilatura.metadata import extract_metadata
except ImportError as _err:  # pragma: no cover
    raise ImportError(
        "trafilatura is required for WebParser. "
        "Install it with: pip install trafilatura"
    ) from _err

try:
    import requests
    from requests.exceptions import ConnectionError as ReqConnectionError
    from requests.exceptions import Timeout as ReqTimeout
    from requests.exceptions import RequestException
except ImportError as _err:  # pragma: no cover
    raise ImportError(
        "requests is required for WebParser. Install it with: pip install requests"
    ) from _err

try:
    from bs4 import BeautifulSoup
except ImportError as _err:  # pragma: no cover
    raise ImportError(
        "beautifulsoup4 is required for WebParser fallback. "
        "Install it with: pip install beautifulsoup4"
    ) from _err

from . import ParsedDocument

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
_REQUEST_TIMEOUT = 15  # seconds
_MIN_SLEEP = 0.5  # seconds – random pre-fetch delay
_MAX_SLEEP = 1.5  # seconds


class WebParser:
    """Fetch and parse web pages into a :class:`~ingestion.parsers.ParsedDocument`.

    Usage
    -----
    >>> parser = WebParser()
    >>> doc = parser.parse("https://en.wikipedia.org/wiki/Retrieval-augmented_generation")
    >>> print(doc.metadata["title"])
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, url: str) -> ParsedDocument:
        """Fetch *url* and return its content as a ``ParsedDocument``.

        Parameters
        ----------
        url:
            Fully qualified URL to fetch (must include scheme, e.g. ``https://``).

        Returns
        -------
        ParsedDocument
            Populated document with ``source_type='web'``.  On error the
            ``text`` field is empty and ``metadata['error']`` describes
            what went wrong.
        """
        log = logger.bind(url=url)
        log.info("web_parser.parse.start")

        # ------------------------------------------------------------------ #
        # Validate URL
        # ------------------------------------------------------------------ #
        if not self._is_valid_url(url):
            log.error("web_parser.invalid_url")
            return self._empty(url, error=f"Invalid URL (missing scheme or netloc): {url!r}")

        # ------------------------------------------------------------------ #
        # Polite rate-limiting delay
        # ------------------------------------------------------------------ #
        delay = random.uniform(_MIN_SLEEP, _MAX_SLEEP)
        log.debug("web_parser.rate_limit_sleep", seconds=round(delay, 3))
        time.sleep(delay)

        # ------------------------------------------------------------------ #
        # Primary: trafilatura
        # ------------------------------------------------------------------ #
        downloaded: str | None = None
        text: str | None = None
        meta_title: str = ""
        meta_author: str = ""
        meta_date: str = ""

        try:
            downloaded = trafilatura.fetch_url(url)
        except Exception as exc:
            log.warning("web_parser.trafilatura_fetch_failed", exc=str(exc))

        if downloaded:
            try:
                text = trafilatura.extract(
                    downloaded,
                    include_comments=False,
                    include_tables=True,
                    output_format="txt",
                    url=url,
                )
            except Exception as exc:
                log.warning("web_parser.trafilatura_extract_failed", exc=str(exc))
                text = None

            # Attempt metadata extraction regardless of whether text was found
            try:
                meta_obj = extract_metadata(downloaded, default_url=url)
                if meta_obj:
                    meta_title = meta_obj.title or ""
                    meta_author = meta_obj.author or ""
                    meta_date = meta_obj.date or ""
            except Exception as exc:
                log.warning("web_parser.trafilatura_metadata_failed", exc=str(exc))

        # ------------------------------------------------------------------ #
        # Fallback: requests + BeautifulSoup
        # ------------------------------------------------------------------ #
        if not text:
            log.info(
                "web_parser.fallback_to_requests_bs4",
                reason="trafilatura_returned_nothing",
            )
            try:
                text, bs4_title = self._fetch_with_requests(url, log)
                if not meta_title and bs4_title:
                    meta_title = bs4_title
            except ReqConnectionError as exc:
                log.error("web_parser.connection_error", exc=str(exc))
                return self._empty(url, error=f"Connection error: {exc}")
            except ReqTimeout as exc:
                log.error("web_parser.timeout", exc=str(exc))
                return self._empty(url, error=f"Request timed out after {_REQUEST_TIMEOUT}s")
            except RequestException as exc:
                log.error("web_parser.request_failed", exc=str(exc))
                return self._empty(url, error=f"HTTP request failed: {exc}")
            except Exception as exc:
                log.error("web_parser.unexpected_error", exc=str(exc))
                return self._empty(url, error=f"Unexpected error: {exc}")

        final_text: str = text or ""
        log.info(
            "web_parser.parse.done",
            words=len(final_text.split()),
            title=meta_title,
        )

        return ParsedDocument(
            text=final_text,
            metadata={
                "url": url,
                "title": meta_title,
                "author": meta_author,
                "date": meta_date,
                "domain": urlparse(url).netloc,
            },
            pages=[],
            source_type="web",
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_valid_url(url: str) -> bool:
        """Return *True* when *url* has both a scheme and a netloc."""
        try:
            parsed = urlparse(url)
            return bool(parsed.scheme) and bool(parsed.netloc)
        except Exception:
            return False

    def _fetch_with_requests(
        self,
        url: str,
        log: structlog.BoundLogger,
    ) -> tuple[str, str]:
        """Fetch *url* with ``requests`` and extract body text via BeautifulSoup.

        Returns
        -------
        tuple[str, str]
            ``(body_text, page_title)``

        Raises
        ------
        requests.exceptions.ConnectionError
        requests.exceptions.Timeout
        requests.exceptions.RequestException
            All raised transparently so the caller can handle them
            appropriately.
        ValueError
            When the HTTP status code is not 200.
        """
        response = requests.get(
            url,
            timeout=_REQUEST_TIMEOUT,
            headers={"User-Agent": _DEFAULT_USER_AGENT},
            allow_redirects=True,
        )

        if response.status_code != 200:
            raise ValueError(
                f"HTTP {response.status_code} received for URL: {url}"
            )

        log.debug(
            "web_parser.requests_ok",
            status=response.status_code,
            content_type=response.headers.get("Content-Type", ""),
        )

        soup = BeautifulSoup(response.text, "html.parser")

        # Extract page title
        title_tag = soup.find("title")
        page_title = title_tag.get_text(strip=True) if title_tag else ""

        # Extract body text
        body = soup.find("body")
        if body:
            body_text = body.get_text(separator="\n", strip=True)
        else:
            body_text = soup.get_text(separator="\n", strip=True)

        return body_text, page_title

    @staticmethod
    def _empty(url: str, *, error: str = "") -> ParsedDocument:
        return ParsedDocument(
            text="",
            metadata={
                "url": url,
                "error": error,
                "domain": urlparse(url).netloc if url else "",
            },
            pages=[],
            source_type="web",
        )
