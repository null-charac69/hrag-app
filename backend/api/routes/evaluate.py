"""
Evaluation API Routes
=====================
Endpoints for offline RAG pipeline quality evaluation using RAGAS.

⚠️  Note on timeouts
--------------------
RAGAS evaluation calls multiple LLM judges internally. For datasets with
many samples this can take several minutes.
"""

from __future__ import annotations

import asyncio
import time

import structlog
from fastapi import APIRouter, HTTPException, status

from api.models import EvaluationRequest, EvaluationResponse, RAGASScores
from evaluation.ragas_evaluator import RAGASEvaluator

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/evaluate", tags=["Evaluation"])


@router.post(
    "",
    response_model=EvaluationResponse,
    summary="Evaluate RAG pipeline quality",
    description=(
        "Run RAGAS evaluation metrics over a batch of question / answer / context "
        "samples. Optionally include `ground_truth` per sample to enable "
        "`context_recall` scoring. "
        "⚠️  **This endpoint is compute-intensive**: each sample triggers multiple "
        "LLM judge calls. Expect 5–60 s per sample depending on dataset size."
    ),
)
async def evaluate(request: EvaluationRequest) -> EvaluationResponse:
    """
    Evaluate the Hybrid RAG pipeline on a batch of labeled samples.

    **Required per sample**
    - `question` — the original user query.
    - `answer` — the RAG-generated answer to evaluate.
    - `contexts` — list of retrieved text chunks used to generate the answer.

    **Optional per sample**
    - `ground_truth` — the reference answer. Required for `context_recall`.

    **Returned scores** (all in [0, 1], higher is better)
    - `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`
    """
    log = logger.bind(num_samples=len(request.samples))
    log.info("Starting RAGAS evaluation")

    # Extract parallel lists expected by RAGASEvaluator
    questions: list[str] = []
    answers: list[str] = []
    contexts: list[list[str]] = []
    ground_truths: list[str | None] = []
    has_any_ground_truth = False

    for idx, sample in enumerate(request.samples):
        if not sample.question or not sample.answer or not sample.contexts:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Sample at index {idx} is missing required fields (question, answer, contexts).",
            )
        questions.append(sample.question)
        answers.append(sample.answer)
        contexts.append(sample.contexts)
        ground_truths.append(sample.ground_truth)
        if sample.ground_truth is not None:
            has_any_ground_truth = True

    if not has_any_ground_truth:
        log.warning("No ground_truths provided — context_recall will be skipped.")

    # Run RAGAS evaluation (sync method → run in thread executor)
    evaluator = RAGASEvaluator()
    t0 = time.perf_counter()

    try:
        loop = asyncio.get_event_loop()
        ragas_result = await loop.run_in_executor(
            None,
            lambda: evaluator.evaluate_dataset(
                questions=questions,
                answers=answers,
                contexts=contexts,
                ground_truths=ground_truths if has_any_ground_truth else None,
                include_recall=request.include_recall and has_any_ground_truth,
            ),
        )
    except Exception as exc:
        log.exception("Unexpected evaluation failure", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Evaluation error: {exc}",
        ) from exc

    elapsed = time.perf_counter() - t0
    log.info(
        "RAGAS evaluation complete",
        duration_s=round(elapsed, 2),
        faithfulness=ragas_result.faithfulness,
        answer_relevancy=ragas_result.answer_relevancy,
    )

    return EvaluationResponse(
        ragas_scores=RAGASScores(
            faithfulness=ragas_result.faithfulness,
            answer_relevancy=ragas_result.answer_relevancy,
            context_precision=ragas_result.context_precision,
            context_recall=ragas_result.context_recall,
        ),
        num_samples=ragas_result.num_samples,
        duration_seconds=ragas_result.duration_seconds,
        errors=ragas_result.errors,
    )
