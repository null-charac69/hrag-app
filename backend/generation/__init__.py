"""
generation/__init__.py
----------------------
Public surface of the ``generation`` package.

Re-exports the four primary symbols so callers can do::

    from generation import GroqClient, PromptBuilder, CitationVerifier, CitationReport
"""

from generation.citation_verifier import CitationReport, CitationVerifier
from generation.groq_client import GroqClient
from generation.prompt_builder import PromptBuilder

__all__ = [
    "GroqClient",
    "PromptBuilder",
    "CitationVerifier",
    "CitationReport",
]
