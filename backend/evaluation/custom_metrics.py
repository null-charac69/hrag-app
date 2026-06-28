"""
custom_metrics.py — Beyond RAGAS: retrieval quality and latency metrics.

These metrics complement RAGAS by measuring the retrieval pipeline quality
(not just the generation quality) and system performance.

Metrics:
- MRR (Mean Reciprocal Rank): Where does the first relevant chunk appear in ranking?
  Formula: MRR = (1/|Q|) × Σ 1/rank_i  where rank_i = rank of first relevant result
  Interpretation: MRR=1.0 means the top result is always the best; MRR=0.5 means
  the best result is typically in position 2.

- NDCG@K (Normalized Discounted Cumulative Gain at K):
  Measures ranking quality across top-K results, penalizing relevant docs that
  appear lower in the ranking. Industry standard for search quality evaluation.

- Chunk Hit Rate@K: What fraction of queries have the ground-truth chunk in top-K?
  Simple binary metric — was the answer chunk retrieved at all?

- Latency statistics: P50, P90, P95 of end-to-end query time.
  Production SLOs typically target P95 < 3 seconds for RAG queries.
"""

import math
import statistics
from dataclasses import dataclass, field
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class LatencyStats:
    """Latency percentile statistics in milliseconds."""
    p50: float
    p90: float
    p95: float
    p99: float
    mean: float
    min: float
    max: float
    sample_count: int


@dataclass
class RetrievalMetrics:
    """Aggregated retrieval quality metrics across an evaluation set."""
    mrr: float
    ndcg_at_5: float
    ndcg_at_10: float
    hit_rate_at_1: float
    hit_rate_at_5: float
    hit_rate_at_10: float
    num_queries: int
    latency: LatencyStats | None = None


class CustomMetricsCalculator:
    """
    Compute standard IR metrics for RAG retrieval quality evaluation.

    Usage:
        calc = CustomMetricsCalculator()
        # For each query, you need the ranked retrieved chunk IDs
        # and the ground truth chunk ID(s)
        metrics = calc.compute_retrieval_metrics(
            ranked_results=[[chunk_id_1, chunk_id_2, ...], ...],
            relevant_ids=[[ground_truth_chunk_id], ...],
        )
    """

    def compute_retrieval_metrics(
        self,
        ranked_results: list[list[str]],
        relevant_ids: list[list[str]],
        latencies_ms: list[float] | None = None,
    ) -> RetrievalMetrics:
        """
        Compute MRR, NDCG@K, Hit Rate@K across a set of queries.

        Args:
            ranked_results: For each query, ordered list of retrieved chunk IDs
            relevant_ids: For each query, set of relevant/ground-truth chunk IDs
            latencies_ms: Optional list of end-to-end latency per query in ms

        Returns:
            RetrievalMetrics with all computed values
        """
        if not ranked_results or len(ranked_results) != len(relevant_ids):
            raise ValueError("ranked_results and relevant_ids must be non-empty and same length")

        mrr_scores = []
        ndcg5_scores = []
        ndcg10_scores = []
        hit_at_1 = []
        hit_at_5 = []
        hit_at_10 = []

        for ranked, relevant_set in zip(ranked_results, relevant_ids):
            relevant = set(relevant_set)

            # MRR: reciprocal of rank of first relevant result
            rr = 0.0
            for rank, chunk_id in enumerate(ranked, start=1):
                if chunk_id in relevant:
                    rr = 1.0 / rank
                    break
            mrr_scores.append(rr)

            # Hit Rate@K: binary — was any relevant chunk in top-K?
            top_1 = set(ranked[:1])
            top_5 = set(ranked[:5])
            top_10 = set(ranked[:10])
            hit_at_1.append(1.0 if relevant & top_1 else 0.0)
            hit_at_5.append(1.0 if relevant & top_5 else 0.0)
            hit_at_10.append(1.0 if relevant & top_10 else 0.0)

            # NDCG@K
            ndcg5_scores.append(self._ndcg_at_k(ranked, relevant, k=5))
            ndcg10_scores.append(self._ndcg_at_k(ranked, relevant, k=10))

        metrics = RetrievalMetrics(
            mrr=round(statistics.mean(mrr_scores), 4),
            ndcg_at_5=round(statistics.mean(ndcg5_scores), 4),
            ndcg_at_10=round(statistics.mean(ndcg10_scores), 4),
            hit_rate_at_1=round(statistics.mean(hit_at_1), 4),
            hit_rate_at_5=round(statistics.mean(hit_at_5), 4),
            hit_rate_at_10=round(statistics.mean(hit_at_10), 4),
            num_queries=len(ranked_results),
            latency=self._compute_latency_stats(latencies_ms) if latencies_ms else None,
        )

        logger.info(
            "Custom retrieval metrics computed",
            mrr=metrics.mrr,
            ndcg_at_10=metrics.ndcg_at_10,
            hit_rate_at_10=metrics.hit_rate_at_10,
            num_queries=metrics.num_queries,
        )
        return metrics

    @staticmethod
    def _ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
        """
        Compute Normalized Discounted Cumulative Gain at K.

        DCG@K = Σ (rel_i / log2(i+1)) for i in 1..K
        NDCG@K = DCG@K / IDCG@K  where IDCG is DCG of perfect ranking

        In our binary relevance setting, rel_i ∈ {0, 1}.
        """
        top_k = ranked[:k]
        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, chunk_id in enumerate(top_k, start=1)
            if chunk_id in relevant
        )
        # Ideal DCG: all relevant docs appear at top positions
        num_relevant_in_k = min(len(relevant), k)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, num_relevant_in_k + 1))

        return dcg / idcg if idcg > 0 else 0.0

    @staticmethod
    def _compute_latency_stats(latencies_ms: list[float]) -> LatencyStats:
        """Compute latency percentiles from a list of millisecond measurements."""
        sorted_lat = sorted(latencies_ms)
        n = len(sorted_lat)

        def percentile(p: float) -> float:
            idx = int(math.ceil(n * p / 100)) - 1
            return round(sorted_lat[max(0, idx)], 1)

        return LatencyStats(
            p50=percentile(50),
            p90=percentile(90),
            p95=percentile(95),
            p99=percentile(99),
            mean=round(statistics.mean(latencies_ms), 1),
            min=round(sorted_lat[0], 1),
            max=round(sorted_lat[-1], 1),
            sample_count=n,
        )

    def citation_accuracy_score(
        self,
        citation_reports: list[dict[str, Any]],
    ) -> dict[str, float]:
        """
        Aggregate citation verification scores across queries.

        Args:
            citation_reports: List of CitationReport dicts with grounding_score field

        Returns:
            Dict with mean_grounding_score, fraction_fully_grounded, fraction_flagged
        """
        if not citation_reports:
            return {}

        grounding_scores = [r.get("grounding_score", 0.0) for r in citation_reports]
        fully_grounded = sum(1 for s in grounding_scores if s >= 0.8)
        flagged = sum(1 for s in grounding_scores if s < 0.5)

        return {
            "mean_grounding_score": round(statistics.mean(grounding_scores), 4),
            "fraction_fully_grounded": round(fully_grounded / len(citation_reports), 4),
            "fraction_flagged": round(flagged / len(citation_reports), 4),
            "num_samples": len(citation_reports),
        }
