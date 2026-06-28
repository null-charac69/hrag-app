"""
config.py — Application configuration via Pydantic Settings.

All settings are loaded from environment variables (or .env file).
Using pydantic-settings v2 for type-safe, validated configuration.

Interview note: pydantic-settings is the industry standard for 12-factor app
config in Python. Alternatives: dynaconf, python-decouple, dataclasses + os.environ.
"""

from functools import lru_cache
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # Ignore unexpected env vars gracefully
    )

    # ── LLM (Groq) ────────────────────────────────────────────────────────────
    groq_api_key: str = Field(..., description="Groq API key (required)")
    groq_model: str = Field(
        default="llama-3.3-70b-versatile",
        description="Groq model identifier. Swap without code changes.",
    )
    groq_temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Low temp = factual, deterministic. Higher = creative.",
    )
    groq_max_tokens: int = Field(default=2048, ge=128, le=32768)

    # ── Qdrant ────────────────────────────────────────────────────────────────
    qdrant_host: str = Field(default="localhost")
    qdrant_port: int = Field(default=6333)
    qdrant_collection_name: str = Field(default="hybrid_rag_docs")

    # ── Embedding Models ──────────────────────────────────────────────────────
    dense_embedding_model: str = Field(default="BAAI/bge-large-en-v1.5")
    sparse_embedding_model: str = Field(default="Qdrant/bm25")
    reranker_model: str = Field(default="BAAI/bge-reranker-large")

    # Dense embedding dimension — BGE-large-en-v1.5 = 1024
    dense_embedding_dim: int = Field(default=1024)

    # ── Retrieval Settings ────────────────────────────────────────────────────
    retrieval_top_k: int = Field(
        default=50,
        description="Candidate chunks retrieved before reranking. High = better recall.",
    )
    rerank_top_k: int = Field(
        default=10,
        description="Final chunks sent to LLM after reranking. 5-10 is typical.",
    )

    # ── Chunking ──────────────────────────────────────────────────────────────
    chunk_size: int = Field(
        default=512,
        description="Max chars per chunk. 512 tokens ≈ 400-512 chars for English text.",
    )
    chunk_overlap: int = Field(
        default=64,
        description="Overlap between consecutive chunks prevents boundary information loss.",
    )

    # ── Citation Verification ─────────────────────────────────────────────────
    citation_overlap_threshold: float = Field(
        default=0.3,
        description="ROUGE-L score threshold for a citation to be considered grounded.",
    )
    enable_nli_verification: bool = Field(
        default=False,
        description="Enable 3rd-layer NLI-based hallucination detection (slower, ~300ms extra).",
    )

    # ── Conversation History ──────────────────────────────────────────────────
    sqlite_db_path: str = Field(default="/app/data/conversations.db")
    max_history_turns: int = Field(
        default=10,
        description="Number of prior conversation turns included in context window.",
    )

    # ── Application ──────────────────────────────────────────────────────────
    backend_host: str = Field(default="0.0.0.0")
    backend_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")

    # ── Frontend ─────────────────────────────────────────────────────────────
    backend_url: str = Field(default="http://localhost:8000")

    # ── Evaluation ───────────────────────────────────────────────────────────
    ragas_use_groq: bool = Field(
        default=True,
        description="Use Groq LLM as RAGAS judge (open-source). False = requires OpenAI key.",
    )

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}")
        return upper

    @property
    def qdrant_url(self) -> str:
        return f"http://{self.qdrant_host}:{self.qdrant_port}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return cached Settings instance.

    Using lru_cache ensures we read from environment only once and reuse
    the same object throughout the application lifecycle. This is the
    FastAPI-recommended dependency injection pattern for settings.
    """
    return Settings()


# Module-level singleton for convenience imports
settings = get_settings()
