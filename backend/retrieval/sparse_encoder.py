"""
sparse_encoder.py — BM25 sparse vector encoding via fastembed.

Uses Qdrant's fastembed library with the Qdrant/bm25 model to generate sparse
vectors that are natively compatible with Qdrant's sparse vector index.

Why BM25 over SPLADE for this project:
- Runs entirely on CPU — no GPU required for ingestion or querying
- Qdrant/bm25 via fastembed integrates directly with Qdrant's sparse index
- For most production workloads, BM25 + dense (RRF) is already very strong
- SPLADE is the upgrade path when evaluation shows vocabulary mismatch gaps

BM25 Formula:
  score(D,Q) = Σ IDF(qi) × [f(qi,D) × (k1+1)] / [f(qi,D) + k1×(1-b+b×|D|/avgdl)]

Where: k1=1.2 (term saturation), b=0.75 (length normalization)
"""

import time
from typing import ClassVar

import structlog
from fastembed import SparseTextEmbedding
from fastembed.sparse.sparse_embedding_base import SparseEmbedding

from config import settings

logger = structlog.get_logger(__name__)


class SparseEncoder:
    """
    BM25 sparse encoder wrapping fastembed's SparseTextEmbedding.

    Produces sparse vectors (indices + values pairs) that represent each text
    as a weighted bag of vocabulary tokens. Qdrant stores these natively in
    an inverted index, enabling efficient keyword-based retrieval.

    Key difference from dense embeddings:
    - Dense: fixed-length float32 vector (1024 dims) — captures semantics
    - Sparse: variable-length (only non-zero vocab terms) — captures exact keywords
    """

    # Class-level singleton — BM25 model is fast to load but only needs one instance
    _model: ClassVar[SparseTextEmbedding | None] = None

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.sparse_embedding_model

    @classmethod
    def _get_model(cls, model_name: str) -> SparseTextEmbedding:
        """Lazy-load the BM25 model (downloads ~50MB on first run)."""
        if cls._model is None:
            logger.info("Loading BM25 sparse model", model=model_name)
            t0 = time.perf_counter()
            cls._model = SparseTextEmbedding(model_name=model_name)
            elapsed = time.perf_counter() - t0
            logger.info(
                "BM25 sparse model loaded",
                model=model_name,
                load_time_seconds=round(elapsed, 2),
            )
        return cls._model

    def _to_indices_values(
        self, embedding: SparseEmbedding
    ) -> tuple[list[int], list[float]]:
        """
        Convert fastembed SparseEmbedding to (indices, values) tuple.

        Qdrant's SparseVector expects separate lists of indices and values,
        not a dict or scipy sparse matrix.
        """
        if embedding.indices is None or len(embedding.indices) == 0:
            return [], []
        return (
            embedding.indices.tolist(),
            embedding.values.tolist(),
        )

    def encode_query(self, text: str) -> tuple[list[int], list[float]]:
        """
        Encode a single query into a sparse BM25 vector.

        Returns:
            (indices, values) — parallel lists where indices[i] is a vocabulary
            token ID and values[i] is its BM25 weight for this text.
        """
        if not text or not text.strip():
            logger.warning("Empty query text for sparse encoding, returning empty vector")
            return [], []

        model = self._get_model(self.model_name)
        # fastembed returns a generator — get the single result
        result = list(model.query_embed([text]))[0]
        return self._to_indices_values(result)

    def encode_documents(
        self, texts: list[str]
    ) -> list[tuple[list[int], list[float]]]:
        """
        Encode a batch of document texts into sparse BM25 vectors.

        Uses fastembed's batch processing which is more efficient than
        calling encode_query repeatedly.

        Returns:
            List of (indices, values) tuples, one per input text.
        """
        if not texts:
            return []

        model = self._get_model(self.model_name)

        # Replace empty texts with placeholder to maintain alignment
        processed = [t if t and t.strip() else "empty" for t in texts]

        t0 = time.perf_counter()
        # fastembed returns a generator — materialize immediately
        embeddings = list(model.passage_embed(processed))
        elapsed = time.perf_counter() - t0

        results = []
        for i, emb in enumerate(embeddings):
            if not texts[i] or not texts[i].strip():
                # Return empty sparse vector for originally empty inputs
                results.append(([], []))
            else:
                results.append(self._to_indices_values(emb))

        logger.debug(
            "BM25 batch encoding complete",
            count=len(texts),
            duration_ms=round(elapsed * 1000, 1),
            throughput_docs_per_sec=round(len(texts) / max(elapsed, 0.001), 1),
            avg_nonzero_terms=round(
                sum(len(r[0]) for r in results) / max(len(results), 1), 1
            ),
        )
        return results
