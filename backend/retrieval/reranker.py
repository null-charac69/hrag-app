"""
reranker.py — Cross-encoder reranking using BAAI/bge-reranker-large.

Cross-encoders fundamentally differ from bi-encoders (embedding models):

Bi-encoder (DenseEmbedder):
  query → [model] → vector_q
  doc   → [model] → vector_d
  similarity = cosine(vector_q, vector_d)
  ✓ Fast: pre-compute doc vectors; query is just a dot product
  ✗ No cross-attention: query and doc don't "see" each other during encoding

Cross-encoder (Reranker):
  [query, doc] → [model] → relevance_score
  ✓ Full cross-attention between query tokens and doc tokens
  ✓ Dramatically higher accuracy (+5 to +15 NDCG@10)
  ✗ Slow: must run full forward pass per (query, doc) pair
  ✗ Cannot pre-compute — only used on top-K candidates

Production pattern: bi-encoder retrieves top-50, cross-encoder reranks to top-10.
"""

import time
from typing import ClassVar

import structlog
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import settings

logger = structlog.get_logger(__name__)


class Reranker:
    """
    Cross-encoder reranker wrapping BAAI/bge-reranker-large.

    Based on xlm-roberta-large (560M parameters). Takes (query, document) pairs
    and outputs a single relevance score per pair. Higher score = more relevant.

    The reranker is the quality multiplier in the pipeline — it compensates for
    the inherent imprecision of fast approximate nearest-neighbor retrieval.
    """

    # Class-level singleton — 560M model should only be loaded once
    _model: ClassVar[AutoModelForSequenceClassification | None] = None
    _tokenizer: ClassVar[AutoTokenizer | None] = None
    _device: ClassVar[str | None] = None

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.reranker_model
        self.top_k = settings.rerank_top_k

    @classmethod
    def _load_model(cls, model_name: str) -> None:
        """Load tokenizer and model once, cache in class attributes."""
        if cls._model is None:
            # Auto-select device
            if torch.cuda.is_available():
                cls._device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                cls._device = "mps"
            else:
                cls._device = "cpu"

            logger.info(
                "Loading cross-encoder reranker",
                model=model_name,
                device=cls._device,
            )
            t0 = time.perf_counter()
            cls._tokenizer = AutoTokenizer.from_pretrained(model_name)
            cls._model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if cls._device == "cuda" else torch.float32,
            )
            cls._model.to(cls._device)
            cls._model.eval()  # Disable dropout for deterministic inference
            elapsed = time.perf_counter() - t0

            logger.info(
                "Reranker model loaded",
                model=model_name,
                device=cls._device,
                load_time_seconds=round(elapsed, 2),
            )

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int | None = None,
    ) -> list[tuple[int, float]]:
        """
        Rerank documents by relevance to the query.

        Args:
            query: User's search query
            documents: List of candidate document chunks
            top_k: How many top results to return (defaults to settings.rerank_top_k)

        Returns:
            List of (original_index, relevance_score) tuples, sorted by score
            descending, limited to top_k. Use original_index to recover the
            document text and metadata from the input list.

        Example:
            results = reranker.rerank("What is RAG?", chunks, top_k=5)
            top_chunks = [chunks[i] for i, score in results]
        """
        if not documents:
            return []

        top_k = top_k or self.top_k
        top_k = min(top_k, len(documents))

        self._load_model(self.model_name)
        model = self.__class__._model
        tokenizer = self.__class__._tokenizer
        device = self.__class__._device

        t0 = time.perf_counter()
        all_scores: list[float] = []

        # Process in batches to avoid OOM errors on large candidate sets
        batch_size = 32
        pairs = [[query, doc] for doc in documents]

        for batch_start in range(0, len(pairs), batch_size):
            batch = pairs[batch_start : batch_start + batch_size]

            # Tokenize (query, doc) pairs — cross-encoder sees both at once
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,          # Hard limit of the model
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                # logits shape: (batch_size, 1) or (batch_size,)
                logits = model(**inputs).logits
                # Squeeze to 1D and convert to Python floats
                scores = logits.squeeze(-1).float().cpu().tolist()
                if isinstance(scores, float):
                    scores = [scores]  # Handle batch_size=1 case
                all_scores.extend(scores)

        elapsed = time.perf_counter() - t0

        # Build (index, score) pairs and sort by score descending
        indexed_scores = list(enumerate(all_scores))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        top_results = indexed_scores[:top_k]

        logger.debug(
            "Reranking complete",
            num_candidates=len(documents),
            top_k=top_k,
            duration_ms=round(elapsed * 1000, 1),
            top_score=round(top_results[0][1], 4) if top_results else None,
            bottom_score=round(top_results[-1][1], 4) if top_results else None,
        )
        return top_results
