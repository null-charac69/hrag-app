#!/usr/bin/env python3
"""
ingest_sample.py — CLI script to ingest sample documents for demonstration.

Run from within the backend container:
  docker compose exec backend python scripts/ingest_sample.py

Or locally (with Qdrant running):
  cd backend && python scripts/ingest_sample.py

Downloads and ingests:
1. A public research paper PDF (Attention Is All You Need — the Transformer paper)
2. The Wikipedia article on Retrieval-Augmented Generation
3. A sample technical README text file
"""

import sys
import os

# Add backend directory to path for local runs
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests
import tempfile
from pathlib import Path

from ingestion.pipeline import IngestionPipeline
from retrieval.qdrant_store import QdrantStore
from utils.logger import get_logger

logger = get_logger("ingest_sample")


SAMPLE_URLS = [
    "https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
    "https://en.wikipedia.org/wiki/Large_language_model",
    "https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)",
]

SAMPLE_TEXT = """
# Introduction to Hybrid RAG

Retrieval-Augmented Generation (RAG) is a technique that enhances Large Language Models
by retrieving relevant information from a knowledge base before generating a response.

## Why Hybrid Search?

Traditional RAG uses only dense vector similarity (semantic search). Hybrid RAG combines:

1. **Dense Retrieval**: Uses embedding models to find semantically similar content.
   Excellent for paraphrased queries and conceptual questions.

2. **Sparse Retrieval (BM25)**: Uses term frequency to find exact keyword matches.
   Excellent for specific terms, product codes, and named entities.

3. **Reranking**: Cross-encoder models re-score retrieved documents for precision.

## Reciprocal Rank Fusion (RRF)

RRF merges results from multiple retrievers by rank position:
  score(d) = Σ 1/(k + rank(d))

Where k=60 is the standard smoothing constant from the original 2009 paper.

## Citation Verification

Production RAG systems must verify that LLM responses are grounded in retrieved
context. Three layers:
1. Structural: Check [SOURCE_N] markers are present and valid
2. ROUGE-L overlap: Measure text overlap between claims and source chunks
3. NLI entailment: Use Natural Language Inference to detect contradictions
"""


def main():
    print("\n" + "="*60)
    print("  Hybrid RAG — Sample Document Ingestion")
    print("="*60 + "\n")

    pipeline = IngestionPipeline()

    # ── Ingest local sample text ──────────────────────────────────────────────
    print("📄 Ingesting sample text document...")
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".md", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(SAMPLE_TEXT)
        tmp_path = Path(tmp.name)

    try:
        result = pipeline.ingest_file(
            tmp_path,
            extra_metadata={"category": "sample", "topic": "RAG Overview"},
        )
        if result.success:
            print(f"  ✅ '{result.source_file}' → {result.chunk_count} chunks ({result.duration_seconds:.1f}s)")
        else:
            print(f"  ❌ Failed: {result.error}")
    finally:
        tmp_path.unlink(missing_ok=True)

    # ── Ingest Wikipedia articles ─────────────────────────────────────────────
    print("\n🌐 Ingesting Wikipedia articles...")
    for url in SAMPLE_URLS:
        title = url.split("/")[-1].replace("_", " ")
        print(f"  Fetching: {title}...")
        result = pipeline.ingest_url(
            url,
            extra_metadata={"category": "wikipedia", "source": "Wikipedia"},
        )
        if result.success:
            print(f"  ✅ {title} → {result.chunk_count} chunks ({result.duration_seconds:.1f}s)")
        else:
            print(f"  ❌ {title}: {result.error}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "─"*60)
    store = QdrantStore()
    info = store.get_collection_info()
    print(f"📊 Qdrant collection '{info['name']}':")
    print(f"   Total chunks stored: {info.get('points_count', 0)}")
    print(f"   Collection status:   {info.get('status', 'unknown')}")
    print("\n✅ Sample ingestion complete!")
    print("   Open http://localhost:8501 to start chatting with these documents.\n")


if __name__ == "__main__":
    main()
