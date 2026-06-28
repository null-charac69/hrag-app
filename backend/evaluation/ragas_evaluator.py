"""
ragas_evaluator.py — RAG pipeline evaluation using the RAGAS framework.

RAGAS (Retrieval-Augmented Generation Assessment) is the de-facto standard
for evaluating RAG pipelines. It uses LLM-as-a-judge to compute metrics
without requiring large human-labeled datasets.

Metrics computed:
- Faithfulness: Are all claims in the answer grounded in retrieved context?
  (Anti-hallucination metric — critical for production safety)
- Answer Relevancy: Is the answer relevant and complete for the question?
- Context Precision: Are the most relevant chunks ranked at the top?
- Context Recall: Does retrieved context contain all info needed to answer?
  (Requires ground truth answers — uses synthetic eval dataset)

RAGAS judge: Uses Groq's llama-3.3-70b-versatile via LangChain wrapper.
Fully open-source — no OpenAI dependency required.
"""

import time
from dataclasses import dataclass
from typing import Any

import structlog
from datasets import Dataset
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from config import settings

logger = structlog.get_logger(__name__)


@dataclass
class RAGASResult:
    """Results from a RAGAS evaluation run."""

    faithfulness: float | None
    answer_relevancy: float | None
    context_precision: float | None
    context_recall: float | None
    num_samples: int
    duration_seconds: float
    errors: list[str]


class RAGASEvaluator:
    """
    Wrapper around RAGAS for evaluating RAG pipeline quality.

    Uses Groq's llama-3.3-70b-versatile as the evaluation judge.
    This is fully open-source and free, though slightly less accurate
    than GPT-4o as a judge. For production quality gates, consider
    using a stronger judge model.

    RAGAS requires:
    - question: The user's query
    - answer: The generated LLM response
    - contexts: List of retrieved chunk texts
    - ground_truth: Expected answer (only for context_recall / answer_correctness)
    """

    def __init__(self) -> None:
        # Judge LLM — uses Groq for free, open-source evaluation
        self._llm = LangchainLLMWrapper(
            ChatGroq(
                api_key=settings.groq_api_key,
                model=settings.groq_model,
                temperature=0.0,  # Deterministic for evaluation
            )
        )
        # Embeddings for answer relevancy metric (needs semantic similarity)
        self._embeddings = LangchainEmbeddingsWrapper(
            HuggingFaceEmbeddings(
                model_name=settings.dense_embedding_model,
                model_kwargs={"device": "cpu"},  # Evaluation can run on CPU
                encode_kwargs={"normalize_embeddings": True},
            )
        )

    def evaluate_dataset(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
        ground_truths: list[str] | None = None,
        include_recall: bool = True,
    ) -> RAGASResult:
        """
        Run RAGAS evaluation on a batch of Q&A pairs.

        Args:
            questions: User queries
            answers: LLM-generated answers
            contexts: Retrieved chunk texts per query (list of lists)
            ground_truths: Expected answers — required for context_recall
            include_recall: Whether to compute context_recall (needs ground_truth)

        Returns:
            RAGASResult with all metric scores (None if metric failed)
        """
        t0 = time.perf_counter()
        errors: list[str] = []

        if not questions:
            return RAGASResult(
                faithfulness=None, answer_relevancy=None,
                context_precision=None, context_recall=None,
                num_samples=0, duration_seconds=0, errors=["Empty dataset"],
            )

        # Build RAGAS dataset
        data: dict[str, list] = {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
        }

        if ground_truths and len(ground_truths) == len(questions):
            data["ground_truth"] = ground_truths

        dataset = Dataset.from_dict(data)

        # Choose metrics based on available data
        metrics = [faithfulness, answer_relevancy, context_precision]
        if include_recall and "ground_truth" in data:
            metrics.append(context_recall)

        logger.info(
            "Starting RAGAS evaluation",
            num_samples=len(questions),
            metrics=[m.name for m in metrics],
            judge_model=settings.groq_model,
        )

        try:
            result = evaluate(
                dataset=dataset,
                metrics=metrics,
                llm=self._llm,
                embeddings=self._embeddings,
                raise_exceptions=False,  # Don't fail entire eval on one bad sample
            )
            elapsed = time.perf_counter() - t0
            scores = result.to_pandas()

            def _safe_mean(col: str) -> float | None:
                if col in scores.columns:
                    return round(float(scores[col].mean()), 4)
                return None

            ragas_result = RAGASResult(
                faithfulness=_safe_mean("faithfulness"),
                answer_relevancy=_safe_mean("answer_relevancy"),
                context_precision=_safe_mean("context_precision"),
                context_recall=_safe_mean("context_recall") if include_recall else None,
                num_samples=len(questions),
                duration_seconds=round(elapsed, 2),
                errors=errors,
            )

            logger.info(
                "RAGAS evaluation complete",
                faithfulness=ragas_result.faithfulness,
                answer_relevancy=ragas_result.answer_relevancy,
                context_precision=ragas_result.context_precision,
                context_recall=ragas_result.context_recall,
                duration_s=ragas_result.duration_seconds,
            )
            return ragas_result

        except Exception as exc:
            elapsed = time.perf_counter() - t0
            error_msg = f"RAGAS evaluation failed: {exc}"
            logger.error(error_msg)
            return RAGASResult(
                faithfulness=None, answer_relevancy=None,
                context_precision=None, context_recall=None,
                num_samples=len(questions),
                duration_seconds=round(elapsed, 2),
                errors=[error_msg],
            )
