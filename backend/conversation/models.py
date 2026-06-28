"""
conversation/models.py
======================
SQLAlchemy 2.0 async models for the Hybrid-RAG conversation layer.

Tables
------
sessions  – one row per chat session
messages  – one row per user/assistant turn
"""

from __future__ import annotations

import datetime
from typing import Any, Optional

from sqlalchemy import (
    DateTime,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    event,
    text,
)
from sqlalchemy.ext.asyncio import (
    AsyncAttrs,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
)

from config import settings

# ---------------------------------------------------------------------------
# Engine & session factory
# ---------------------------------------------------------------------------

engine = create_async_engine(
    f"sqlite+aiosqlite:///{settings.sqlite_db_path}",
    echo=False,
    future=True,
    connect_args={
        # Enable WAL mode for better concurrent read performance
        "check_same_thread": False,
    },
)


# Enable WAL mode and foreign-key enforcement on every new connection
@event.listens_for(engine.sync_engine, "connect")
def _set_sqlite_pragmas(dbapi_conn, _connection_record):  # noqa: ANN001
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.close()


AsyncSessionLocal: async_sessionmaker[AsyncSession] = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
    autocommit=False,
)


# ---------------------------------------------------------------------------
# Declarative base
# ---------------------------------------------------------------------------


class Base(AsyncAttrs, DeclarativeBase):
    """Shared declarative base for all ORM models."""


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class Session(Base):
    """Represents a single conversation session."""

    __tablename__ = "sessions"

    session_id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
        comment="UUID-based session identifier",
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.datetime.now(datetime.timezone.utc),
        comment="UTC timestamp when the session was created",
    )
    last_active: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.datetime.now(datetime.timezone.utc),
        onupdate=lambda: datetime.datetime.now(datetime.timezone.utc),
        comment="UTC timestamp of the most recent activity",
    )
    extra_metadata: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSON,
        nullable=True,
        default=None,
        comment="Arbitrary key-value metadata (user agent, source app, etc.)",
    )

    # Relationship – cascade deletes messages when session is deleted
    messages: Mapped[list["Message"]] = relationship(
        "Message",
        back_populates="session",
        cascade="all, delete-orphan",
        lazy="select",
        order_by="Message.timestamp",
    )

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"<Session id={self.session_id!r} "
            f"last_active={self.last_active.isoformat()}>"
        )


class Message(Base):
    """Represents a single user or assistant message within a session."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
        comment="Auto-incrementing surrogate key",
    )
    session_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("sessions.session_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="Parent session identifier",
    )
    role: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        comment="Speaker role: 'user' or 'assistant'",
    )
    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        comment="Raw text content of the message",
    )
    timestamp: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.datetime.now(datetime.timezone.utc),
        index=True,
        comment="UTC timestamp when the message was recorded",
    )
    retrieved_chunk_ids: Mapped[Optional[list[str]]] = mapped_column(
        JSON,
        nullable=True,
        default=None,
        comment="List of chunk IDs retrieved from the vector/BM25 index",
    )
    citations: Mapped[Optional[list[dict[str, Any]]]] = mapped_column(
        JSON,
        nullable=True,
        default=None,
        comment="Structured citation objects [{source, page, score, ...}]",
    )
    latency_ms: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
        default=None,
        comment="End-to-end latency in milliseconds for this turn",
    )

    # Back-reference
    session: Mapped["Session"] = relationship(
        "Session",
        back_populates="messages",
    )

    def __repr__(self) -> str:  # pragma: no cover
        preview = self.content[:40].replace("\n", " ")
        return (
            f"<Message id={self.id} role={self.role!r} "
            f"session={self.session_id!r} preview={preview!r}>"
        )


# ---------------------------------------------------------------------------
# Database initialisation
# ---------------------------------------------------------------------------


async def init_db() -> None:
    """Create all tables if they do not already exist.

    Safe to call multiple times (uses CREATE TABLE IF NOT EXISTS semantics
    via SQLAlchemy's ``checkfirst`` default).
    """
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
