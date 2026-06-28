"""
conversation/__init__.py
=========================
Public API surface for the conversation package.

Exports
-------
SessionManager
    Async session/message manager backed by SQLite.
init_db
    Coroutine that creates all ORM tables on first run.
"""

from conversation.models import init_db
from conversation.session_manager import SessionManager

__all__ = [
    "SessionManager",
    "init_db",
]
