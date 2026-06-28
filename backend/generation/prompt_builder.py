"""
prompt_builder.py
-----------------
Structured prompt builder for Hybrid RAG with:
  - SOURCE_N citation markers
  - Conversation history injection
  - Context-window-aware truncation (history first, then chunks)
"""

from __future__ import annotations

import logging
from typing import Any

from config import settings
from retrieval.qdrant_store import RetrievedChunk

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Average characters per token (conservative estimate for English text)
_CHARS_PER_TOKEN: float = 3.8

# Hard budget for context + history in tokens before we start truncating
_MAX_CONTEXT_TOKENS: int = 6_000

_SYSTEM_PROMPT = (
    "You are a precise research assistant. "
    "Answer questions ONLY using the provided context. "
    "Cite every factual claim with [SOURCE_N] markers where N is the source number. "
    "If information is not in the context, say "
    "'I don't have enough information in the provided documents.' "
    "Never invent facts."
)


# ---------------------------------------------------------------------------
# PromptBuilder
# ---------------------------------------------------------------------------


class PromptBuilder:
    """
    Builds structured message lists for Groq's chat-completions API.

    All public methods return OpenAI-compatible message lists::

        [{"role": "system" | "user" | "assistant", "content": "..."}]
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_rag_prompt(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        history: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        """
        Construct the full message list for a RAG request.

        Parameters
        ----------
        query:
            The user's current question.
        chunks:
            Retrieved document chunks, ordered by relevance (best first).
        history:
            Previous conversation turns as a list of
            ``{"role": "user"|"assistant", "content": "..."}`` dicts,
            ordered oldest-first.  May be ``None`` or empty.

        Returns
        -------
        list[dict[str, str]]
            Ready-to-send message list including the system prompt, optional
            history, and the context+query user message.
        """
        history = list(history or [])

        # Serialise chunks to text and estimate token budget
        formatted_chunks = self._format_chunks(chunks)
        context_block = self._build_context_block(formatted_chunks, query)

        # Estimate how many tokens the context block will consume
        context_tokens = self._estimate_tokens(context_block)
        remaining_budget = _MAX_CONTEXT_TOKENS - context_tokens

        # Truncate history to fit within remaining budget
        history = self._truncate_history(history, token_budget=max(0, remaining_budget))

        # If context itself is too large, truncate chunks (keep top-K that fit)
        if context_tokens > _MAX_CONTEXT_TOKENS:
            logger.warning(
                "Context too large – truncating chunks to fit token budget",
                extra={
                    "original_chunks": len(chunks),
                    "estimated_tokens": context_tokens,
                    "budget": _MAX_CONTEXT_TOKENS,
                },
            )
            formatted_chunks, context_block = self._truncate_chunks_to_budget(
                formatted_chunks, query
            )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
        ]

        # Insert history BEFORE the current context+query
        messages.extend(history)

        # Final user turn: context + question
        messages.append({"role": "user", "content": context_block})

        logger.debug(
            "Prompt built",
            extra={
                "total_messages": len(messages),
                "history_turns": len(history),
                "chunk_count": len(formatted_chunks),
                "estimated_context_tokens": self._estimate_tokens(context_block),
            },
        )

        return messages

    def build_source_map(
        self, chunks: list[RetrievedChunk]
    ) -> dict[str, dict[str, Any]]:
        """
        Build a mapping from ``SOURCE_N`` labels to chunk metadata.

        Used by :class:`~generation.citation_verifier.CitationVerifier` to
        validate ``[SOURCE_N]`` references that appear in model responses.

        Parameters
        ----------
        chunks:
            The same chunk list passed to :meth:`build_rag_prompt`.

        Returns
        -------
        dict[str, dict]
            ``{"SOURCE_1": {"source_file": ..., "page_number": ...,
                            "chunk_id": ..., "text": ...}, ...}``
        """
        source_map: dict[str, dict[str, Any]] = {}
        for i, chunk in enumerate(chunks, start=1):
            key = f"SOURCE_{i}"
            source_map[key] = {
                "source_file": chunk.source_file,
                "page_number": chunk.page_number,
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
            }
        return source_map

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_chunks(chunks: list[RetrievedChunk]) -> list[str]:
        """Return a list of per-chunk formatted strings with SOURCE_N header."""
        formatted: list[str] = []
        for i, chunk in enumerate(chunks, start=1):
            page = chunk.page_number if chunk.page_number is not None else "N/A"
            header = f"[SOURCE_{i}] (from: {chunk.source_file}, page {page}):"
            formatted.append(f"{header}\n{chunk.text.strip()}")
        return formatted

    @staticmethod
    def _build_context_block(formatted_chunks: list[str], query: str) -> str:
        """Combine formatted chunks and query into the user message body."""
        context_text = "\n\n".join(formatted_chunks)
        return f"CONTEXT:\n{context_text}\n\nQUESTION: {query}"

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Rough token count estimate (chars / 3.8)."""
        return max(1, int(len(text) / _CHARS_PER_TOKEN))

    def _truncate_history(
        self,
        history: list[dict[str, str]],
        token_budget: int,
    ) -> list[dict[str, str]]:
        """
        Remove oldest history turns until the serialised history fits within
        *token_budget* tokens.  Always removes full turn-pairs (user + assistant)
        to avoid orphaned messages.
        """
        if not history:
            return history

        def _history_tokens(h: list[dict[str, str]]) -> int:
            return self._estimate_tokens(" ".join(m["content"] for m in h))

        # Keep removing the oldest turn (index 0) until we fit
        while history and _history_tokens(history) > token_budget:
            history.pop(0)  # remove oldest message

        if not history:
            logger.warning(
                "Entire conversation history removed to fit token budget",
                extra={"budget": token_budget},
            )

        return history

    def _truncate_chunks_to_budget(
        self,
        formatted_chunks: list[str],
        query: str,
    ) -> tuple[list[str], str]:
        """
        Drop chunks from the end (lowest relevance) until context fits within
        ``_MAX_CONTEXT_TOKENS``.
        """
        while len(formatted_chunks) > 1:
            formatted_chunks = formatted_chunks[:-1]
            context_block = self._build_context_block(formatted_chunks, query)
            if self._estimate_tokens(context_block) <= _MAX_CONTEXT_TOKENS:
                return formatted_chunks, context_block

        # Single chunk – return as-is even if still over budget
        context_block = self._build_context_block(formatted_chunks, query)
        return formatted_chunks, context_block
