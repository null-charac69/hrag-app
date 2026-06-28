#!/usr/bin/env python3
"""
generate_eval_dataset.py — Auto-generate a RAGAS evaluation dataset.

Since collecting human-labeled Q&A pairs is expensive, this script uses the
LLM to generate synthetic evaluation questions from the ingested documents.

This is the standard approach in production RAG teams:
1. Retrieve random chunks from the vector store
2. For each chunk, ask the LLM to generate a question that can be answered from it
3. Use the chunk as context and generate a ground truth answer
4. Store as {question, answer, contexts, ground_truth} for RAGAS evaluation

Run:
  docker compose exec backend python scripts/generate_eval_dataset.py
  # Outputs: /app/data/eval_dataset.json
"""

import sys
import os
import json
import random
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from groq import Groq

from config import settings
from retrieval.qdrant_store import QdrantStore
from utils.logger import get_logger

logger = get_logger("eval_dataset_gen")

OUTPUT_PATH = "/app/data/eval_dataset.json"
NUM_SAMPLES = 20  # Generate 20 Q&A pairs


def generate_qa_from_chunk(client: Groq, chunk_text: str) -> dict | None:
    """Use LLM to generate a Q&A pair grounded in a chunk."""
    prompt = f"""Given this text passage, generate ONE specific question that can be
answered directly from the passage. Then provide the answer.

PASSAGE:
{chunk_text[:1500]}

Respond in this exact JSON format (no extra text):
{{
  "question": "...",
  "answer": "..."
}}"""

    try:
        response = client.chat.completions.create(
            model=settings.groq_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=512,
        )
        content = response.choices[0].message.content.strip()
        # Extract JSON from response
        start = content.find("{")
        end = content.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(content[start:end])
    except Exception as e:
        print(f"    Warning: Failed to generate Q&A: {e}")
    return None


def main():
    print("\n" + "="*60)
    print("  Hybrid RAG — Evaluation Dataset Generation")
    print("="*60 + "\n")

    store = QdrantStore()
    client = Groq(api_key=settings.groq_api_key)

    # Sample random chunks from Qdrant
    print(f"📋 Sampling {NUM_SAMPLES} chunks from Qdrant...")
    try:
        info = store.get_collection_info()
        total_points = info.get("points_count", 0)
        if total_points == 0:
            print("❌ No documents in Qdrant. Run ingest_sample.py first.")
            return
        print(f"   Total chunks available: {total_points}")
    except Exception as e:
        print(f"❌ Cannot connect to Qdrant: {e}")
        return

    # Scroll a sample of points
    result, _ = store._client.scroll(
        collection_name=settings.qdrant_collection_name,
        limit=min(NUM_SAMPLES * 3, 200),  # Get extra to allow filtering
        with_payload=True,
        with_vectors=False,
    )

    chunks = [p for p in result if p.payload and len(p.payload.get("text", "")) > 200]
    if not chunks:
        print("❌ No usable chunks found.")
        return

    # Sample randomly
    sampled = random.sample(chunks, min(NUM_SAMPLES, len(chunks)))

    # Generate Q&A pairs
    eval_samples = []
    print(f"\n🤖 Generating {len(sampled)} Q&A pairs with {settings.groq_model}...")

    for i, point in enumerate(sampled, 1):
        payload = point.payload
        chunk_text = payload.get("text", "")
        source_file = payload.get("source_file", "unknown")
        page_num = payload.get("page_number")

        print(f"  [{i}/{len(sampled)}] {source_file[:40]}...", end=" ", flush=True)
        qa = generate_qa_from_chunk(client, chunk_text)

        if qa and qa.get("question") and qa.get("answer"):
            eval_samples.append({
                "question": qa["question"],
                "answer": qa["answer"],
                "contexts": [chunk_text],
                "ground_truth": qa["answer"],
                "metadata": {
                    "source_file": source_file,
                    "page_number": page_num,
                    "chunk_id": str(point.id),
                }
            })
            print("✅")
        else:
            print("⚠️  skipped")

        # Respect Groq rate limits
        time.sleep(0.5)

    # Save dataset
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_samples, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Generated {len(eval_samples)} evaluation samples")
    print(f"   Saved to: {OUTPUT_PATH}")
    print("\n   Load in the Evaluation page of the UI to run RAGAS metrics.\n")


if __name__ == "__main__":
    main()
