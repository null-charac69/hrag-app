"""
hybrid_search.py — Orchestrates the complete retrieval pipeline.

Pipeline:
  Query → DenseEmbedder (BGE-large) + SparseEncoder (BM25)
        → Qdrant hybrid search (server-side RRF fusion)
        → Reranker (BGE-reranker-large cross-encoder)
        → Top-K final chunks

This module is the single entry point for all retrieval operations.
"""

import time
from dataclasses import dataclass, field

import structlog

from config import settings
from retrieval.embedder import DenseEmbedder
from retrieval.qdrant_store import QdrantStore, RetrievedChunk
from retrieval.reranker import Reranker
from retrieval.sparse_encoder import SparseEncoder

logger = structlog.get_logger(__name__)


@dataclass
class SearchResult:
    """
    Final result returned to the API layer after the full retrieval pipeline.

    Includes both the chunks and detailed retrieval metadata for debugging,
    evaluation, and citation verification.
    """

    chunks: list[RetrievedChunk]
    query: str
    # Timing breakdown (milliseconds)
    embedding_time_ms: float = 0.0
    retrieval_time_ms: float = 0.0
    reranking_time_ms: float = 0.0
    total_time_ms: float = 0.0
    # Counts for observability
    candidates_before_rerank: int = 0
    final_chunks: int = 0


class HybridSearchPipeline:
    """
    End-to-end hybrid retrieval pipeline.

    Encapsulates the three-stage retrieval process:
    1. Dual encoding (dense + sparse) of the query
    2. Qdrant hybrid search with server-side RRF fusion
    3. Cross-encoder reranking for precision

    Designed to be instantiated once at startup and reused across requests.
    All components use lazy loading with class-level singletons.
    """

    def __init__(self) -> None:
        self.embedder = DenseEmbedder()
        self.sparse_encoder = SparseEncoder()
        self.qdrant = QdrantStore()
        self.reranker = Reranker()

    async def search(
        self,
        query: str,
        top_k_retrieve: int | None = None,
        top_k_rerank: int | None = None,
        filter_doc_ids: list[str] | None = None,
        filter_source_files: list[str] | None = None,
    ) -> SearchResult:
        """
        Execute the full hybrid retrieval pipeline for a query.

        Args:
            query: Natural language user question
            top_k_retrieve: Candidates to retrieve before reranking (default: 50)
            top_k_rerank: Final chunks after reranking (default: 10)
            filter_doc_ids: Restrict to specific document IDs (optional)
            filter_source_files: Restrict to specific source files (optional)

        Returns:
            SearchResult with ranked chunks and timing metadata
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        top_k_retrieve = top_k_retrieve or settings.retrieval_top_k
        top_k_rerank = top_k_rerank or settings.rerank_top_k

        overall_start = time.perf_counter()
        log = logger.bind(query_preview=query[:80])

        # ── Stage 1: Dual encoding ─────────────────────────────────────────────
        t0 = time.perf_counter()
        dense_vector = self.embedder.embed_query(query)
        sparse_indices, sparse_values = self.sparse_encoder.encode_query(query)
        embedding_time = (time.perf_counter() - t0) * 1000

        log.debug(
            "Query encoded",
            dense_dim=len(dense_vector),
            sparse_terms=len(sparse_indices),
            duration_ms=round(embedding_time, 1),
        )

        # ── Stage 2: Qdrant hybrid search (dense + sparse → RRF) ──────────────
        t0 = time.perf_counter()
        candidates: list[RetrievedChunk] = await self.qdrant.hybrid_search(
            dense_vector=dense_vector,
            sparse_indices=sparse_indices,
            sparse_values=sparse_values,
            top_k=top_k_retrieve,
            filter_doc_ids=filter_doc_ids,
            filter_source_files=filter_source_files,
        )
        retrieval_time = (time.perf_counter() - t0) * 1000

        if not candidates:
            log.warning("No candidates retrieved from Qdrant")
            return SearchResult(
                chunks=[],
                query=query,
                embedding_time_ms=round(embedding_time, 1),
                retrieval_time_ms=round(retrieval_time, 1),
            )

        log.debug(
            "Hybrid retrieval complete",
            num_candidates=len(candidates),
            top_candidate_score=round(candidates[0].score, 4),
            duration_ms=round(retrieval_time, 1),
        )

        # ── Stage 3: Cross-encoder reranking ──────────────────────────────────
        t0 = time.perf_counter()
        candidate_texts = [c.text for c in candidates]

        # Reranker returns (original_index, score) pairs sorted by relevance
        ranked = self.reranker.rerank(
            query=query,
            documents=candidate_texts,
            top_k=top_k_rerank,
        )
        reranking_time = (time.perf_counter() - t0) * 1000

        # Reconstruct final chunk list in reranked order
        final_chunks = []
        for original_idx, rerank_score in ranked:
            chunk = candidates[original_idx]
            # Override the RRF score with the cross-encoder score for transparency
            chunk.score = round(rerank_score, 6)
            final_chunks.append(chunk)

        total_time = (time.perf_counter() - overall_start) * 1000

        log.info(
            "Retrieval pipeline complete",
            candidates_retrieved=len(candidates),
            final_chunks=len(final_chunks),
            embedding_ms=round(embedding_time, 1),
            retrieval_ms=round(retrieval_time, 1),
            reranking_ms=round(reranking_time, 1),
            total_ms=round(total_time, 1),
        )

        return SearchResult(
            chunks=final_chunks,
            query=query,
            embedding_time_ms=round(embedding_time, 1),
            retrieval_time_ms=round(retrieval_time, 1),
            reranking_time_ms=round(reranking_time, 1),
            total_time_ms=round(total_time, 1),
            candidates_before_rerank=len(candidates),
            final_chunks=len(final_chunks),
        )
