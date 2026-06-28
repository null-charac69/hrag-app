"""
frontend/utils/api_client.py

Synchronous HTTP client for calling the FastAPI backend.
All methods are class methods — no async, compatible with Streamlit's execution model.
"""

import httpx
import os
from typing import Any

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
_TIMEOUT = httpx.Timeout(120.0, connect=10.0)


class APIClient:
    """Thin synchronous wrapper around the Hybrid RAG FastAPI backend."""

    base_url: str = BACKEND_URL

    # ------------------------------------------------------------------
    # Ingest endpoints
    # ------------------------------------------------------------------

    @classmethod
    def upload_file(cls, file_bytes: bytes, filename: str) -> dict:
        """POST /ingest/file — upload a document for ingestion.

        Args:
            file_bytes: Raw bytes of the file.
            filename:   Original filename (used to detect MIME type).

        Returns:
            JSON response dict from the backend, or {"error": ...} on failure.
        """
        try:
            with httpx.Client(timeout=_TIMEOUT) as client:
                files = {"file": (filename, file_bytes, _mime_for(filename))}
                resp = client.post(f"{cls.base_url}/ingest/file", files=files)
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            return {"error": str(exc)}

    @classmethod
    def ingest_url(cls, url: str) -> dict:
        """POST /ingest/url — ingest a web page by URL.

        Args:
            url: Fully qualified URL to scrape and ingest.

        Returns:
            JSON response dict from the backend, or {"error": ...} on failure.
        """
        try:
            with httpx.Client(timeout=_TIMEOUT) as client:
                resp = client.post(
                    f"{cls.base_url}/ingest/url",
                    json={"url": url},
                )
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            return {"error": str(exc)}

    @classmethod
    def list_documents(cls) -> list[dict]:
        """GET /ingest/documents — list all ingested documents.

        Returns:
            List of document metadata dicts, or [{"error": ...}] on failure.
        """
        try:
            with httpx.Client(timeout=_TIMEOUT) as client:
                resp = client.get(f"{cls.base_url}/ingest/documents")
                resp.raise_for_status()
                data = resp.json()
                # Accept both {"documents": [...]} and a raw list
                if isinstance(data, list):
                    return data
                return data.get("documents", data.get("data", []))
        except Exception as exc:
            return [{"error": str(exc)}]

    @classmethod
    def delete_document(cls, doc_id: str) -> bool:
        """DELETE /ingest/documents/{doc_id} — remove a document and its chunks.

        Args:
            doc_id: Document identifier returned by list_documents.

        Returns:
            True on success, False otherwise.
        """
        try:
            with httpx.Client(timeout=_TIMEOUT) as client:
                resp = client.delete(
                    f"{cls.base_url}/ingest/documents/{doc_id}"
                )
                resp.raise_for_status()
                return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Query endpoint
    # ------------------------------------------------------------------

    @classmethod
    def query(cls, question: str, top_k: int = 10) -> dict:
        """POST /query — single-turn retrieval + generation.

        Args:
            question: The user's question.
            top_k:    Number of context chunks to retrieve (default 10).

        Returns:
            Response dict containing answer, sources, grounding_score, etc.
        """
        try:
            with httpx.Client(timeout=_TIMEOUT) as client:
                resp = client.post(
                    f"{cls.base_url}/query",
                    json={"question": question, "top_k": top_k},
                )
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    # Chat endpoints
    # ------------------------------------------------------------------

    @classmethod
    def chat(
        cls,
        message: str,
        session_id: str | None = None,
        top_k: int = 10,
    ) -> dict:
        """POST /chat — multi-turn conversational RAG.

        Args:
            message:    The user's chat message.
            session_id: Existing session ID for conversation continuity.
            top_k:      Number of context chunks to retrieve.

        Returns:
            Response dict with answer, session_id, sources, grounding_score.
        """
        payload: dict[str, Any] = {"query": message, "top_k": top_k}
        if session_id:
            payload["session_id"] = session_id
        try:
            with httpx.Client(timeout=_TIMEOUT) as client:
                resp = client.post(f"{cls.base_url}/chat", json=payload)
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            return {"error": str(exc)}

    @classmethod
    def get_sessions(cls) -> list[dict]:
        """GET /chat/sessions — list all active chat sessions.

        Returns:
            List of session metadata dicts.
        """
        try:
            with httpx.Client(timeout=_TIMEOUT) as client:
                resp = client.get(f"{cls.base_url}/chat/sessions")
                resp.raise_for_status()
                data = resp.json()
                if isinstance(data, list):
                    return data
                return data.get("sessions", [])
        except Exception as exc:
            return [{"error": str(exc)}]

    @classmethod
    def get_history(cls, session_id: str) -> list[dict]:
        """GET /chat/sessions/{session_id}/history — fetch conversation history.

        Args:
            session_id: The session whose history to retrieve.

        Returns:
            Ordered list of {role, content} message dicts.
        """
        try:
            with httpx.Client(timeout=_TIMEOUT) as client:
                resp = client.get(
                    f"{cls.base_url}/chat/sessions/{session_id}/history"
                )
                resp.raise_for_status()
                data = resp.json()
                if isinstance(data, list):
                    return data
                return data.get("history", [])
        except Exception as exc:
            return [{"error": str(exc)}]

    @classmethod
    def delete_session(cls, session_id: str) -> bool:
        """DELETE /chat/sessions/{session_id} — purge a chat session.

        Args:
            session_id: The session to delete.

        Returns:
            True on success, False otherwise.
        """
        try:
            with httpx.Client(timeout=_TIMEOUT) as client:
                resp = client.delete(
                    f"{cls.base_url}/chat/sessions/{session_id}"
                )
                resp.raise_for_status()
                return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Evaluation endpoint
    # ------------------------------------------------------------------

    @classmethod
    def evaluate(cls, samples: list[dict]) -> dict:
        """POST /evaluate — run RAGAS evaluation on provided samples.

        Args:
            samples: List of dicts with keys: question, answer, contexts,
                     ground_truth (ground_truth is optional but recommended).

        Returns:
            Dict with metric scores: faithfulness, answer_relevancy,
            context_precision, context_recall, etc.
        """
        try:
            with httpx.Client(timeout=_TIMEOUT) as client:
                resp = client.post(
                    f"{cls.base_url}/evaluate",
                    json={"samples": samples},
                )
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    # Health endpoint
    # ------------------------------------------------------------------

    @classmethod
    def health(cls) -> dict:
        """GET /health — retrieve system health status.

        Returns:
            Dict with status, qdrant_connected, document_count, models, etc.
        """
        try:
            with httpx.Client(timeout=httpx.Timeout(5.0)) as client:
                resp = client.get(f"{cls.base_url}/health")
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            return {"error": str(exc), "status": "unhealthy"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mime_for(filename: str) -> str:
    """Return an appropriate MIME type for the given filename."""
    ext = filename.rsplit(".", 1)[-1].lower()
    mime_map = {
        "pdf": "application/pdf",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "txt": "text/plain",
        "md": "text/markdown",
    }
    return mime_map.get(ext, "application/octet-stream")
