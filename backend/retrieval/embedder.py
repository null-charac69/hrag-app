"""
embedder.py — Dense vector embedding using BAAI/bge-large-en-v1.5.

BGE (BAAI General Embedding) models are the top-ranked open-source embedding
models on the MTEB benchmark. The v1.5 variant produces 1024-dimensional vectors
and requires an instruction prefix for queries (but NOT for documents).

Architecture: BERT-large encoder → CLS token pooling → L2 normalization
Parameters: ~335M | MTEB Score: 64.23 | License: MIT
"""

import time
from functools import lru_cache
from typing import ClassVar

import numpy as np
import structlog
import torch
from sentence_transformers import SentenceTransformer

from config import settings

logger = structlog.get_logger(__name__)

# BGE-specific query prefix — critical for retrieval quality.
# Documents are encoded WITHOUT this prefix (asymmetric retrieval).
# Source: BAAI/bge-large-en-v1.5 model card on HuggingFace.
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseEmbedder:
    """
    Wrapper around BGE-large-en-v1.5 for dense vector retrieval.

    Design decisions:
    - Singleton model via class-level attribute to avoid reloading between requests
    - Lazy loading: model is loaded on first call, not at import time
    - Automatic device detection: CUDA > MPS (Apple Silicon) > CPU
    - Unit-normalized output: required for cosine similarity in Qdrant
    """

    # Class-level singleton to share model across all DenseEmbedder instances.
    # This prevents loading the ~1.3GB model multiple times in the same process.
    _model: ClassVar[SentenceTransformer | None] = None
    _device: ClassVar[str | None] = None

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.dense_embedding_model
        self.embedding_dim = settings.dense_embedding_dim

    @classmethod
    def _get_model(cls, model_name: str) -> SentenceTransformer:
        """Load model once and cache in class attribute."""
        if cls._model is None:
            # Determine best available device
            if torch.cuda.is_available():
                cls._device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                cls._device = "mps"
            else:
                cls._device = "cpu"

            logger.info(
                "Loading dense embedding model",
                model=model_name,
                device=cls._device,
            )
            t0 = time.perf_counter()
            cls._model = SentenceTransformer(model_name, device=cls._device)
            elapsed = time.perf_counter() - t0
            logger.info(
                "Dense embedding model loaded",
                model=model_name,
                device=cls._device,
                load_time_seconds=round(elapsed, 2),
            )
        return cls._model

    def _encode(
        self,
        texts: list[str],
        prefix: str = "",
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        Core encoding method.

        Args:
            texts: Input strings to embed
            prefix: Optional instruction prefix (used for queries only)
            batch_size: Number of texts to process at once

        Returns:
            Float32 numpy array of shape (len(texts), embedding_dim), L2-normalized
        """
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        model = self._get_model(self.model_name)

        # Prepend prefix to each text if provided
        processed = [f"{prefix}{t}" for t in texts] if prefix else texts

        embeddings = model.encode(
            processed,
            batch_size=batch_size,
            normalize_embeddings=True,   # Unit-normalize for cosine similarity
            show_progress_bar=len(texts) > 100,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def embed_query(self, text: str) -> list[float]:
        """
        Embed a single query with the BGE instruction prefix.

        The prefix is crucial — it signals to the model that this is a search
        query rather than a document to be indexed. Omitting it degrades
        retrieval quality by ~2-3 NDCG points on MTEB benchmarks.
        """
        if not text or not text.strip():
            raise ValueError("Query text cannot be empty")
        vectors = self._encode([text], prefix=_BGE_QUERY_PREFIX)
        return vectors[0].tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of document chunks WITHOUT instruction prefix.

        Documents are encoded in their natural form. The asymmetric encoding
        (different treatment of queries vs documents) is a key feature of BGE
        models that improves retrieval over symmetric approaches.
        """
        if not texts:
            return []
        # Filter out empty strings but track positions for alignment
        non_empty = [(i, t) for i, t in enumerate(texts) if t and t.strip()]
        if not non_empty:
            return [[] for _ in texts]

        indices, valid_texts = zip(*non_empty)
        vectors = self._encode(list(valid_texts), prefix="")

        # Rebuild full list maintaining original positions
        result: list[list[float]] = [[] for _ in texts]
        for idx, vec in zip(indices, vectors):
            result[idx] = vec.tolist()
        return result

    def embed_batch(
        self,
        texts: list[str],
        is_query: bool = False,
        batch_size: int = 32,
    ) -> list[list[float]]:
        """Generic batch embedding with query/document mode selection."""
        prefix = _BGE_QUERY_PREFIX if is_query else ""
        t0 = time.perf_counter()
        vectors = self._encode(texts, prefix=prefix, batch_size=batch_size)
        elapsed = time.perf_counter() - t0
        logger.debug(
            "Batch embedding complete",
            count=len(texts),
            is_query=is_query,
            duration_ms=round(elapsed * 1000, 1),
            throughput_docs_per_sec=round(len(texts) / max(elapsed, 0.001), 1),
        )
        return vectors.tolist()
