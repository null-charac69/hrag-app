"""
conversation/session_manager.py
================================
Async SQLite-backed session and message manager for the Hybrid-RAG pipeline.

Usage
-----
    manager = SessionManager()
    sid = await manager.create_session()
    await manager.add_message(sid, "user", "Hello!")
    history = await manager.get_history(sid)
"""

from __future__ import annotations

import uuid
import datetime
from typing import Any, Optional

import structlog
from sqlalchemy import func, select, delete
from sqlalchemy.exc import NoResultFound, SQLAlchemyError

from conversation.models import (
    AsyncSessionLocal,
    Message,
    Session,
)

logger: structlog.stdlib.BoundLogger = structlog.get_logger(__name__)


class SessionManager:
    """High-level async interface over the SQLite conversation store.

    All public methods are coroutines and are safe to call concurrently
    (each acquires its own short-lived database session).
    """

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    async def create_session(
        self,
        session_id: Optional[str] = None,
        extra_metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """Create a new conversation session.

        Parameters
        ----------
        session_id:
            Custom identifier.  If *None* a UUID4 string is generated.
        extra_metadata:
            Arbitrary JSON-serialisable dict stored alongside the session
            (e.g. ``{"user_agent": "...", "app_version": "1.2.3"}``).

        Returns
        -------
        str
            The (possibly auto-generated) session identifier.
        """
        sid = session_id or str(uuid.uuid4())
        now = datetime.datetime.now(datetime.timezone.utc)

        async with AsyncSessionLocal() as db:
            try:
                # Idempotent: if session already exists, return its id
                existing = await db.get(Session, sid)
                if existing is not None:
                    logger.info(
                        "session_already_exists",
                        session_id=sid,
                    )
                    return sid

                session = Session(
                    session_id=sid,
                    created_at=now,
                    last_active=now,
                    extra_metadata=extra_metadata,
                )
                db.add(session)
                await db.commit()
                logger.info("session_created", session_id=sid)
                return sid

            except SQLAlchemyError as exc:
                await db.rollback()
                logger.error(
                    "session_create_failed",
                    session_id=sid,
                    error=str(exc),
                    exc_info=True,
                )
                raise

    # ------------------------------------------------------------------
    # Message persistence
    # ------------------------------------------------------------------

    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        retrieved_chunk_ids: Optional[list[str]] = None,
        citations: Optional[list[dict[str, Any]]] = None,
        latency_ms: Optional[int] = None,
    ) -> int:
        """Persist a message and refresh the session's ``last_active`` timestamp.

        Parameters
        ----------
        session_id:
            Target session.  Raises ``ValueError`` if not found.
        role:
            ``"user"`` or ``"assistant"``.
        content:
            Message text.
        retrieved_chunk_ids:
            List of chunk/document IDs that were fetched from the index.
        citations:
            Structured citation payloads attached to an assistant turn.
        latency_ms:
            Round-trip latency for this RAG turn (assistant messages only).

        Returns
        -------
        int
            Primary key of the newly inserted ``Message`` row.
        """
        if role not in {"user", "assistant"}:
            raise ValueError(
                f"role must be 'user' or 'assistant', got {role!r}"
            )

        now = datetime.datetime.now(datetime.timezone.utc)

        async with AsyncSessionLocal() as db:
            try:
                # Validate session existence
                session = await db.get(Session, session_id)
                if session is None:
                    logger.warning(
                        "add_message_session_not_found",
                        session_id=session_id,
                    )
                    raise ValueError(
                        f"Session {session_id!r} not found.  "
                        "Call create_session() first."
                    )

                msg = Message(
                    session_id=session_id,
                    role=role,
                    content=content,
                    timestamp=now,
                    retrieved_chunk_ids=retrieved_chunk_ids,
                    citations=citations,
                    latency_ms=latency_ms,
                )
                db.add(msg)

                # Refresh session activity timestamp
                session.last_active = now

                await db.commit()
                await db.refresh(msg)

                logger.debug(
                    "message_persisted",
                    session_id=session_id,
                    message_id=msg.id,
                    role=role,
                    latency_ms=latency_ms,
                )
                return msg.id

            except (ValueError, SQLAlchemyError):
                await db.rollback()
                raise
            except Exception as exc:
                await db.rollback()
                logger.error(
                    "add_message_unexpected_error",
                    session_id=session_id,
                    error=str(exc),
                    exc_info=True,
                )
                raise

    # ------------------------------------------------------------------
    # History retrieval
    # ------------------------------------------------------------------

    async def get_history(
        self,
        session_id: str,
        limit: Optional[int] = 10,
    ) -> list[dict[str, str]]:
        """Return the most recent *limit* turns for a session.

        Returns a chronologically ordered list of ``{"role": ..., "content": ...}``
        dicts suitable for direct injection into an LLM chat prompt.

        Parameters
        ----------
        session_id:
            Target session.
        limit:
            Maximum number of messages to return.  Pass ``0`` or a negative
            value to return the complete history.

        Returns
        -------
        list[dict]
            Chronologically ordered ``[{role, content}, ...]`` or ``[]`` if
            the session does not exist or has no messages.
        """
        async with AsyncSessionLocal() as db:
            try:
                # Verify session exists – return empty list if not found
                session = await db.get(Session, session_id)
                if session is None:
                    logger.warning(
                        "get_history_session_not_found",
                        session_id=session_id,
                    )
                    return []

                stmt = (
                    select(Message)
                    .where(Message.session_id == session_id)
                    .order_by(Message.timestamp.desc())
                )
                if limit and limit > 0:
                    stmt = stmt.limit(limit)

                result = await db.execute(stmt)
                rows = result.scalars().all()

                # Re-sort ascending so the LLM sees them in order
                history = [
                    {"role": msg.role, "content": msg.content}
                    for msg in sorted(rows, key=lambda m: m.timestamp)
                ]

                logger.debug(
                    "history_fetched",
                    session_id=session_id,
                    message_count=len(history),
                )
                return history

            except SQLAlchemyError as exc:
                logger.error(
                    "get_history_db_error",
                    session_id=session_id,
                    error=str(exc),
                    exc_info=True,
                )
                return []

    # ------------------------------------------------------------------
    # Session listing
    # ------------------------------------------------------------------

    async def list_sessions(self) -> list[dict[str, Any]]:
        """Return summary information for all sessions.

        Returns
        -------
        list[dict]
            Each entry has keys: ``session_id``, ``created_at``,
            ``last_active``, ``message_count``, ``extra_metadata``.
        """
        async with AsyncSessionLocal() as db:
            try:
                stmt = (
                    select(
                        Session.session_id,
                        Session.created_at,
                        Session.last_active,
                        Session.extra_metadata,
                        func.count(Message.id).label("message_count"),
                    )
                    .outerjoin(Message, Message.session_id == Session.session_id)
                    .group_by(Session.session_id)
                    .order_by(Session.last_active.desc())
                )
                result = await db.execute(stmt)
                rows = result.all()

                sessions = [
                    {
                        "session_id": row.session_id,
                        "created_at": row.created_at.isoformat(),
                        "last_active": row.last_active.isoformat(),
                        "message_count": row.message_count,
                        "extra_metadata": row.extra_metadata,
                    }
                    for row in rows
                ]

                logger.debug("sessions_listed", count=len(sessions))
                return sessions

            except SQLAlchemyError as exc:
                logger.error(
                    "list_sessions_db_error",
                    error=str(exc),
                    exc_info=True,
                )
                return []

    # ------------------------------------------------------------------
    # Session deletion
    # ------------------------------------------------------------------

    async def delete_session(self, session_id: str) -> bool:
        """Delete a session and all its messages (cascade).

        Parameters
        ----------
        session_id:
            Identifier of the session to remove.

        Returns
        -------
        bool
            ``True`` if the session existed and was deleted, ``False`` if it
            was not found (graceful no-op).
        """
        async with AsyncSessionLocal() as db:
            try:
                session = await db.get(Session, session_id)
                if session is None:
                    logger.warning(
                        "delete_session_not_found",
                        session_id=session_id,
                    )
                    return False

                await db.delete(session)
                await db.commit()
                logger.info("session_deleted", session_id=session_id)
                return True

            except SQLAlchemyError as exc:
                await db.rollback()
                logger.error(
                    "delete_session_db_error",
                    session_id=session_id,
                    error=str(exc),
                    exc_info=True,
                )
                raise
