"""
groq_client.py
--------------
Production-grade Groq LLM client wrapper with:
  - Streaming and non-streaming generation
  - Exponential-backoff retry via tenacity
  - Structured logging (model, tokens, latency)
"""

from __future__ import annotations

import logging
import time
from collections.abc import Generator
from typing import Any

from groq import (
    APIConnectionError,
    AuthenticationError,
    Groq,
    RateLimitError,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
    RetryError,
)

from config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Custom exception hierarchy
# ---------------------------------------------------------------------------


class GroqClientError(Exception):
    """Base exception for GroqClient failures."""


class GroqAuthError(GroqClientError):
    """Raised when Groq rejects our API key – do NOT retry."""


class GroqRateLimitError(GroqClientError):
    """Raised when Groq enforces a rate limit."""


class GroqConnectionError(GroqClientError):
    """Raised on transient network failures."""


# ---------------------------------------------------------------------------
# Retry predicate: retry on rate-limit and connection issues only
# ---------------------------------------------------------------------------

_RETRYABLE = retry_if_exception_type((RateLimitError, APIConnectionError))


def _is_auth_error(exc: BaseException) -> bool:
    return isinstance(exc, AuthenticationError)


# ---------------------------------------------------------------------------
# GroqClient
# ---------------------------------------------------------------------------


class GroqClient:
    """
    Thin, production-ready wrapper around the Groq Python SDK.

    Usage::

        client = GroqClient()

        # Non-streaming
        response = client.generate(messages)

        # Streaming
        for chunk in client.generate(messages, stream=True):
            print(chunk, end="", flush=True)

        # With automatic retry
        response = client.generate_with_retry(messages)
    """

    def __init__(self) -> None:
        self._client = Groq(api_key=settings.groq_api_key)
        logger.info(
            "GroqClient initialised",
            extra={"model": settings.groq_model},
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        messages: list[dict[str, str]],
        stream: bool = False,
    ) -> str | Generator[str, None, None]:
        """
        Call the Groq chat-completions API.

        Parameters
        ----------
        messages:
            OpenAI-compatible message list, e.g.
            ``[{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]``
        stream:
            If *True*, returns a generator that yields text chunks as they
            arrive.  If *False* (default), blocks until the full response is
            available and returns it as a single string.

        Returns
        -------
        str | Generator[str, None, None]
        """
        if stream:
            return self._generate_streaming(messages)
        return self._generate_blocking(messages)

    def generate_with_retry(
        self,
        messages: list[dict[str, str]],
        max_retries: int = 3,
    ) -> str:
        """
        Non-streaming generation with tenacity-powered exponential backoff.

        Retry policy
        ------------
        - Retries on :class:`groq.RateLimitError` and
          :class:`groq.APIConnectionError` up to *max_retries* times.
        - Waits ``2^attempt`` seconds between retries (2 s, 4 s, 8 s …).
        - **Never** retries on :class:`groq.AuthenticationError` (fail fast).

        Raises
        ------
        GroqAuthError
            When the API key is invalid.
        GroqRateLimitError | GroqConnectionError
            When all retries are exhausted.
        """

        @retry(
            retry=_RETRYABLE,
            stop=stop_after_attempt(max_retries),
            wait=wait_exponential(multiplier=1, exp_base=2, min=2, max=60),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=False,
        )
        def _call() -> str:
            try:
                return self._generate_blocking(messages)
            except AuthenticationError as exc:
                # Convert to our custom error and bypass tenacity retry
                raise GroqAuthError(
                    "Groq authentication failed – check GROQ_API_KEY"
                ) from exc
            except RateLimitError as exc:
                logger.warning(
                    "Groq rate-limit hit, will retry",
                    extra={"error": str(exc)},
                )
                raise
            except APIConnectionError as exc:
                logger.warning(
                    "Groq connection error, will retry",
                    extra={"error": str(exc)},
                )
                raise

        try:
            return _call()
        except RetryError as exc:
            original = exc.last_attempt.exception()
            if isinstance(original, RateLimitError):
                raise GroqRateLimitError(
                    f"Groq rate-limit persisted after {max_retries} retries"
                ) from original
            raise GroqConnectionError(
                f"Groq connection failed after {max_retries} retries"
            ) from original

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_request_kwargs(self) -> dict[str, Any]:
        """Return common keyword arguments for the completions API."""
        return {
            "model": settings.groq_model,
            "temperature": settings.groq_temperature,
            "max_tokens": settings.groq_max_tokens,
        }

    def _generate_blocking(self, messages: list[dict[str, str]]) -> str:
        """Blocking (non-streaming) chat completion."""
        kwargs = self._build_request_kwargs()

        logger.info(
            "Groq request starting",
            extra={
                "model": kwargs["model"],
                "message_count": len(messages),
                "stream": False,
            },
        )

        t0 = time.perf_counter()
        completion = self._client.chat.completions.create(
            messages=messages,  # type: ignore[arg-type]
            stream=False,
            **kwargs,
        )
        latency_ms = (time.perf_counter() - t0) * 1_000

        choice = completion.choices[0]
        usage = completion.usage

        logger.info(
            "Groq response received",
            extra={
                "model": kwargs["model"],
                "finish_reason": choice.finish_reason,
                "prompt_tokens": usage.prompt_tokens if usage else None,
                "completion_tokens": usage.completion_tokens if usage else None,
                "total_tokens": usage.total_tokens if usage else None,
                "latency_ms": round(latency_ms, 2),
            },
        )

        content = choice.message.content
        if content is None:
            raise GroqClientError("Groq returned an empty content field.")
        return content

    def _generate_streaming(
        self, messages: list[dict[str, str]]
    ) -> Generator[str, None, None]:
        """Streaming chat completion – yields text chunks."""
        kwargs = self._build_request_kwargs()

        logger.info(
            "Groq request starting",
            extra={
                "model": kwargs["model"],
                "message_count": len(messages),
                "stream": True,
            },
        )

        t0 = time.perf_counter()

        try:
            stream = self._client.chat.completions.create(
                messages=messages,  # type: ignore[arg-type]
                stream=True,
                **kwargs,
            )

            finish_reason: str | None = None
            for chunk in stream:
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content
                finish_reason = chunk.choices[0].finish_reason or finish_reason

            latency_ms = (time.perf_counter() - t0) * 1_000
            logger.info(
                "Groq streaming response complete",
                extra={
                    "model": kwargs["model"],
                    "finish_reason": finish_reason,
                    "latency_ms": round(latency_ms, 2),
                },
            )

        except AuthenticationError as exc:
            raise GroqAuthError(
                "Groq authentication failed – check GROQ_API_KEY"
            ) from exc
        except RateLimitError as exc:
            raise GroqRateLimitError("Groq rate-limit during streaming") from exc
        except APIConnectionError as exc:
            raise GroqConnectionError("Groq connection error during streaming") from exc
