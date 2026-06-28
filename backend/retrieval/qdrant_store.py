"""
qdrant_store.py — Qdrant vector database client and operations.

Wraps the Qdrant Python client to provide a clean interface for:
- Collection creation/management (dense + sparse named vectors)
- Upserting chunks with both dense and sparse embeddings
- Hybrid search using Qdrant's prefetch + RRF fusion API
- Payload filtering by document metadata
- Collection stats and document management

Qdrant's hybrid search API (v1.10+):
  Use `prefetch` to run dense and sparse searches independently,
  then merge with `query=FusionQuery(fusion=Fusion.RRF)`.
  This is done server-side in Rust — extremely efficient.
"""

import uuid
from dataclasses import dataclass
from typing import Any

import structlog
from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    Fusion,
    FusionQuery,
    MatchAny,
    MatchValue,
    PointStruct,
    Prefetch,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from config import settings

logger = structlog.get_logger(__name__)


@dataclass
class RetrievedChunk:
    """A chunk returned from Qdrant with its similarity score and metadata."""

    chunk_id: str
    score: float
    text: str
    metadata: dict[str, Any]
    doc_id: str
    source_file: str
    chunk_index: int
    page_number: int | None = None
    section_title: str | None = None


class QdrantStore:
    """
    Qdrant vector store for hybrid RAG retrieval.

    Collection layout:
    - Named vector "dense": float32[1024], cosine distance — BGE-large embeddings
    - Named sparse vector "sparse": BM25 weights — fastembed Qdrant/bm25 output
    - Payload: all chunk metadata (text, doc_id, source_file, page_number, etc.)

    Storing text in payload (not just the vector) is a deliberate decision:
    it avoids a second database roundtrip to fetch chunk content after retrieval.
    """

    def __init__(self) -> None:
        # Synchronous client for setup/admin operations
        self._client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            timeout=30,
        )
        # Async client for request-time operations
        self._async_client = AsyncQdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            timeout=30,
        )
        self.collection = settings.qdrant_collection_name

    def initialize_collection(self, recreate: bool = False) -> None:
        """
        Create the Qdrant collection with dense + sparse vector config.

        Called once at application startup. Idempotent by default (recreate=False).

        Args:
            recreate: If True, drops and recreates the collection. Use only for
                     development resets — destructive in production!
        """
        existing = [c.name for c in self._client.get_collections().collections]

        if self.collection in existing:
            if recreate:
                logger.warning(
                    "Recreating collection — all existing data will be lost",
                    collection=self.collection,
                )
                self._client.delete_collection(self.collection)
            else:
                logger.info(
                    "Collection already exists, skipping creation",
                    collection=self.collection,
                )
                return

        logger.info("Creating Qdrant collection", collection=self.collection)
        self._client.create_collection(
            collection_name=self.collection,
            vectors_config={
                # Dense: BGE-large-en-v1.5 → 1024-dim cosine similarity
                "dense": VectorParams(
                    size=settings.dense_embedding_dim,
                    distance=Distance.COSINE,
                    on_disk=False,  # Keep in RAM for fast retrieval
                )
            },
            sparse_vectors_config={
                # Sparse: BM25 tokens → variable-length inverted index
                "sparse": SparseVectorParams(
                    index=SparseIndexParams(
                        on_disk=False,  # Keep BM25 index in memory
                    )
                )
            },
        )

        # Create payload index on doc_id for fast document-level operations
        self._client.create_payload_index(
            collection_name=self.collection,
            field_name="doc_id",
            field_schema="keyword",
        )
        # Index on source_file for filtering by document name
        self._client.create_payload_index(
            collection_name=self.collection,
            field_name="source_file",
            field_schema="keyword",
        )
        logger.info("Collection created successfully", collection=self.collection)

    def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
        dense_embeddings: list[list[float]],
        sparse_embeddings: list[tuple[list[int], list[float]]],
    ) -> int:
        """
        Store document chunks with their embeddings in Qdrant.

        Args:
            chunks: List of chunk dicts with keys: text, doc_id, source_file,
                   chunk_index, page_number, section_title, metadata
            dense_embeddings: One float32[1024] vector per chunk
            sparse_embeddings: One (indices, values) tuple per chunk

        Returns:
            Number of chunks successfully upserted
        """
        if not chunks:
            return 0

        if not (len(chunks) == len(dense_embeddings) == len(sparse_embeddings)):
            raise ValueError(
                f"Mismatched lengths: chunks={len(chunks)}, "
                f"dense={len(dense_embeddings)}, sparse={len(sparse_embeddings)}"
            )

        points = []
        for chunk, dense_vec, (sparse_idx, sparse_val) in zip(
            chunks, dense_embeddings, sparse_embeddings
        ):
            # Use provided chunk_id or generate a new UUID
            point_id = chunk.get("chunk_id") or str(uuid.uuid4())

            # Build payload: everything stored here is retrievable post-query
            payload = {
                "text": chunk["text"],
                "doc_id": chunk["doc_id"],
                "source_file": chunk["source_file"],
                "chunk_index": chunk.get("chunk_index", 0),
                "page_number": chunk.get("page_number"),
                "section_title": chunk.get("section_title"),
                "char_start": chunk.get("char_start"),
                "char_end": chunk.get("char_end"),
                **chunk.get("metadata", {}),
            }

            point = PointStruct(
                id=point_id,
                payload=payload,
                vector={
                    "dense": dense_vec,
                    "sparse": SparseVector(
                        indices=sparse_idx,
                        values=sparse_val,
                    ),
                },
            )
            points.append(point)

        # Qdrant's upsert is idempotent — re-uploading same ID updates the point
        self._client.upsert(
            collection_name=self.collection,
            points=points,
            wait=True,  # Wait for indexing to complete before returning
        )
        logger.info("Chunks upserted to Qdrant", count=len(points))
        return len(points)

    async def hybrid_search(
        self,
        dense_vector: list[float],
        sparse_indices: list[int],
        sparse_values: list[float],
        top_k: int = 50,
        filter_doc_ids: list[str] | None = None,
        filter_source_files: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """
        Execute hybrid search: dense + sparse retrieval fused with RRF.

        This is the core retrieval operation. Qdrant processes this server-side:
        1. Run dense HNSW search → top_k candidates
        2. Run sparse inverted index search → top_k candidates
        3. Apply Reciprocal Rank Fusion to merge → final ranked list

        RRF formula: score(d) = Σ 1/(k + rank(d))  where k=60 (standard constant)
        Source: Cormack et al. 2009, "Reciprocal Rank Fusion outperforms Condorcet"

        Args:
            dense_vector: Query embedding from DenseEmbedder
            sparse_indices, sparse_values: BM25 query encoding from SparseEncoder
            top_k: Total candidates to return after fusion
            filter_doc_ids: If set, restrict search to these document IDs
            filter_source_files: If set, restrict search to these source files
        """
        # Build optional metadata filter
        qdrant_filter = self._build_filter(filter_doc_ids, filter_source_files)

        results = await self._async_client.query_points(
            collection_name=self.collection,
            prefetch=[
                # Stage 1a: Dense retrieval via HNSW graph
                Prefetch(
                    query=dense_vector,
                    using="dense",
                    limit=top_k,
                    filter=qdrant_filter,
                ),
                # Stage 1b: Sparse retrieval via inverted index (BM25)
                Prefetch(
                    query=SparseVector(
                        indices=sparse_indices,
                        values=sparse_values,
                    ),
                    using="sparse",
                    limit=top_k,
                    filter=qdrant_filter,
                ),
            ],
            # Stage 2: Server-side RRF fusion of the two candidate lists
            query=FusionQuery(fusion=Fusion.RRF),
            limit=top_k,
            with_payload=True,  # Include chunk text and metadata
            with_vectors=False,  # Don't return vectors (save bandwidth)
        )

        chunks = []
        for point in results.points:
            payload = point.payload or {}
            chunk = RetrievedChunk(
                chunk_id=str(point.id),
                score=point.score,
                text=payload.get("text", ""),
                metadata={
                    k: v
                    for k, v in payload.items()
                    if k not in {"text", "doc_id", "source_file", "chunk_index"}
                },
                doc_id=payload.get("doc_id", ""),
                source_file=payload.get("source_file", ""),
                chunk_index=payload.get("chunk_index", 0),
                page_number=payload.get("page_number"),
                section_title=payload.get("section_title"),
            )
            chunks.append(chunk)

        logger.debug(
            "Hybrid search complete",
            num_results=len(chunks),
            top_score=round(chunks[0].score, 4) if chunks else None,
        )
        return chunks

    def delete_document(self, doc_id: str) -> bool:
        """
        Delete all chunks belonging to a document by doc_id.

        Returns True if any points were deleted, False if no points found.
        """
        # First check if any points exist for this doc_id
        count_result = self._client.count(
            collection_name=self.collection,
            count_filter=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
        )
        if count_result.count == 0:
            logger.info("Document not found in Qdrant", doc_id=doc_id)
            return False

        self._client.delete(
            collection_name=self.collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
                )
            ),
        )
        logger.info("Document deleted from Qdrant", doc_id=doc_id)
        return True

    def get_collection_info(self) -> dict[str, Any]:
        """Return collection statistics (compatible with Qdrant 1.7–1.10+)."""
        info = self._client.get_collection(self.collection)
        return {
            "name": self.collection,
            # vectors_count removed in Qdrant 1.9 — use points_count instead
            "points_count": getattr(info, "points_count", None),
            "status": info.status.value if hasattr(info.status, "value") else str(info.status),
            "optimizer_status": (
                info.optimizer_status.status.value
                if info.optimizer_status and hasattr(info.optimizer_status, "status")
                else None
            ),
        }

    def list_documents(self) -> list[dict[str, Any]]:
        """
        List unique documents in the collection.

        Scrolls through all payloads and aggregates by doc_id.
        For large collections (>100K docs), consider maintaining a separate
        document registry table instead.
        """
        doc_map: dict[str, dict] = {}

        # Scroll through all points to find unique documents
        offset = None
        while True:
            result, next_offset = self._client.scroll(
                collection_name=self.collection,
                limit=1000,
                offset=offset,
                with_payload=["doc_id", "source_file", "chunk_index"],
                with_vectors=False,
            )
            for point in result:
                payload = point.payload or {}
                doc_id = payload.get("doc_id", "")
                if doc_id not in doc_map:
                    doc_map[doc_id] = {
                        "doc_id": doc_id,
                        "source_file": payload.get("source_file", ""),
                        "chunk_count": 0,
                    }
                doc_map[doc_id]["chunk_count"] += 1

            if next_offset is None:
                break
            offset = next_offset

        return list(doc_map.values())

    @staticmethod
    def _build_filter(
        doc_ids: list[str] | None,
        source_files: list[str] | None,
    ) -> Filter | None:
        """Build a Qdrant Filter from optional doc/file constraints."""
        conditions = []
        if doc_ids:
            conditions.append(
                FieldCondition(key="doc_id", match=MatchAny(any=doc_ids))
            )
        if source_files:
            conditions.append(
                FieldCondition(key="source_file", match=MatchAny(any=source_files))
            )
        return Filter(must=conditions) if conditions else None
