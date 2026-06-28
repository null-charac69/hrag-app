# 🔍 Hybrid RAG Pipeline

**Production-grade Retrieval-Augmented Generation** with dense vector search, BM25 sparse retrieval, cross-encoder reranking, and citation verification.

> Built to demonstrate the most in-demand skill on AI/ML engineering job descriptions.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────┐
│   Query Encoding        │
│ • BGE-large-en-v1.5    │  ← Dense (1024-dim vectors)
│ • BM25 via fastembed   │  ← Sparse (term frequency weights)
└──────────┬──────────────┘
           │
    ┌──────┴──────┐
    ▼             ▼
Dense Search  Sparse Search
(Qdrant HNSW) (Inverted Index)
    │             │
    └──────┬──────┘
           ▼
    RRF Fusion (Qdrant)
    Server-side merging
           │
           ▼
   BGE-reranker-large
   Cross-encoder scoring
    Top-K final chunks
           │
           ▼
   Citation Verification
   ROUGE-L grounding check
           │
           ▼
   Groq LLM Generation
   (llama-3.3-70b-versatile)
           │
           ▼
  Answer + [SOURCE_N] citations
```

## Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| Vector DB | **Qdrant 1.9** | Native dense+sparse hybrid, Rust core, RRF built-in |
| Dense Embedding | **BAAI/bge-large-en-v1.5** | #1 open-source MTEB score (64.23), 1024-dim |
| Sparse Search | **BM25 via fastembed** | CPU-only, integrates natively with Qdrant |
| Fusion | **Reciprocal Rank Fusion** | Rank-based, no score normalization needed |
| Reranker | **BAAI/bge-reranker-large** | 560M cross-encoder, +10 NDCG@10 improvement |
| LLM | **Groq → llama-3.3-70b** | 800+ tok/s, configurable model |
| Citation Check | **ROUGE-L overlap** | Layer 2 grounding verification |
| Evaluation | **RAGAS** | Faithfulness, relevancy, precision, recall |
| API | **FastAPI** | Async, auto-docs, Prometheus metrics |
| UI | **Streamlit** | Python-native chat + upload + eval dashboard |
| History | **SQLite + SQLAlchemy** | Zero-config, queryable conversation store |
| Deployment | **Docker Compose** | One command, all services |

---

## Quick Start

### Prerequisites
- Docker + Docker Compose v2
- A [Groq API key](https://console.groq.com) (free tier available)

### 1. Clone and configure

```bash
git clone <repo-url>
cd hybrid-rag
cp .env.example .env
# Edit .env — add your GROQ_API_KEY
```

### 2. Start all services

```bash
make up
# or: docker compose up --build -d
```

This starts:
- **Qdrant** at `http://localhost:6333` (dashboard at `/dashboard`)
- **FastAPI** at `http://localhost:8000` (API docs at `/docs`)
- **Streamlit** at `http://localhost:8501`

> ⏳ First startup takes 3-5 minutes — BGE models (~1.5GB + 2.2GB) download on first run.

### 3. Load sample documents

```bash
make ingest
# or: docker compose exec backend python scripts/ingest_sample.py
```

Ingests Wikipedia articles on RAG, LLMs, and the Transformer architecture.

### 4. Start chatting

Open **http://localhost:8501** → Chat page → ask questions about the ingested documents.

---

## Project Structure

```
hybrid-rag/
├── docker-compose.yml        # All services in one file
├── .env.example              # Configuration template
├── Makefile                  # Convenience commands
│
├── backend/                  # FastAPI application
│   ├── main.py               # App entrypoint, middleware, routes
│   ├── config.py             # Pydantic settings
│   │
│   ├── ingestion/            # Document processing
│   │   ├── parsers/          # PDF, DOCX, web, text parsers
│   │   ├── chunker.py        # RecursiveCharacterTextSplitter
│   │   └── pipeline.py       # Orchestrator (parse→chunk→embed→store)
│   │
│   ├── retrieval/            # Hybrid search
│   │   ├── embedder.py       # BGE-large-en-v1.5 dense embeddings
│   │   ├── sparse_encoder.py # BM25 sparse encoding (fastembed)
│   │   ├── qdrant_store.py   # Qdrant client + hybrid search
│   │   ├── reranker.py       # BGE-reranker-large cross-encoder
│   │   └── hybrid_search.py  # Full pipeline orchestrator
│   │
│   ├── generation/           # LLM interaction
│   │   ├── groq_client.py    # Groq API with retry
│   │   ├── prompt_builder.py # Structured prompts with [SOURCE_N]
│   │   └── citation_verifier.py # 2-layer citation grounding check
│   │
│   ├── conversation/         # Chat history
│   │   ├── models.py         # SQLAlchemy 2.0 async models
│   │   └── session_manager.py # CRUD for sessions/messages
│   │
│   ├── evaluation/           # Quality metrics
│   │   ├── ragas_evaluator.py # RAGAS (faithfulness, relevancy, etc.)
│   │   └── custom_metrics.py  # MRR, NDCG@K, Hit Rate, latency
│   │
│   ├── api/                  # FastAPI routes
│   │   ├── models.py         # Pydantic request/response schemas
│   │   └── routes/           # ingest / query / chat / evaluate
│   │
│   ├── utils/                # Cross-cutting concerns
│   │   ├── logger.py         # structlog + request ID
│   │   └── metrics.py        # Prometheus counters/histograms
│   │
│   └── scripts/
│       ├── ingest_sample.py          # Load demo documents
│       └── generate_eval_dataset.py  # Synthetic RAGAS test set
│
└── frontend/                 # Streamlit UI
    ├── app.py                # Main page (landing + status)
    ├── utils/api_client.py   # httpx calls to FastAPI
    └── pages/
        ├── 1_Upload.py       # File/URL ingestion UI
        ├── 2_Chat.py         # Multi-turn chat with citations
        └── 3_Evaluate.py     # RAGAS evaluation dashboard
```

---

## API Reference

Full interactive docs at **http://localhost:8000/docs**

### Core Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/ingest/file` | Upload a PDF/DOCX/TXT/MD file |
| `POST` | `/ingest/url` | Ingest a web page by URL |
| `GET` | `/ingest/documents` | List all ingested documents |
| `DELETE` | `/ingest/documents/{doc_id}` | Remove a document |
| `POST` | `/query` | Single-turn RAG query |
| `POST` | `/chat` | Multi-turn chat (creates/continues session) |
| `GET` | `/chat/sessions` | List conversation sessions |
| `GET` | `/chat/sessions/{id}/history` | Get conversation history |
| `POST` | `/evaluate` | Run RAGAS evaluation on a dataset |
| `GET` | `/health` | System health check |
| `GET` | `/metrics` | Prometheus metrics |

---

## Configuration

All settings in `.env` (see `.env.example`):

```bash
# LLM — swap without code changes
GROQ_MODEL=llama-3.3-70b-versatile   # or: llama-3.1-8b-instant, mixtral-8x7b-32768

# Retrieval tuning
RETRIEVAL_TOP_K=50   # Candidates before reranking
RERANK_TOP_K=10      # Final chunks sent to LLM

# Chunking
CHUNK_SIZE=512
CHUNK_OVERLAP=64

# Citation verification
CITATION_OVERLAP_THRESHOLD=0.3  # ROUGE-L threshold for grounding check
```

---

## Evaluation

### Run RAGAS evaluation

```bash
# Generate synthetic eval dataset from ingested docs
make eval

# Then open http://localhost:8501 → Evaluate page
# Upload the generated /app/data/eval_dataset.json
```

### Metrics explained

| Metric | Range | Target | What it measures |
|--------|-------|--------|-----------------|
| Faithfulness | 0–1 | ≥ 0.85 | Are LLM claims grounded in retrieved context? |
| Answer Relevancy | 0–1 | ≥ 0.80 | Is the answer relevant to the question? |
| Context Precision | 0–1 | ≥ 0.70 | Are retrieved chunks actually relevant? |
| Context Recall | 0–1 | ≥ 0.75 | Does context contain all needed information? |

---

## Useful Commands

```bash
make up          # Start all services
make down        # Stop all services
make logs        # Follow all service logs
make logs-backend # Backend logs only
make health      # Check service health
make ingest      # Load sample documents
make eval        # Generate evaluation dataset
make shell-backend # Shell into backend container
make clean       # Remove all data (destructive!)
```

---

## Interview Preparation Notes

### Key design decisions to know:

1. **Why Qdrant over Pinecone/ChromaDB?**
   Qdrant is self-hosted, open-source (Apache 2.0), has native sparse+dense hybrid search with RRF built into the server (Rust core), and is the leading choice for production self-hosted deployments.

2. **Why BM25 over SPLADE for sparse retrieval?**
   BM25 via fastembed runs on CPU only — no GPU required. SPLADE produces better semantic retrieval but needs GPU inference (340M model). For most use cases, BM25+dense RRF matches SPLADE+dense performance while being simpler to deploy.

3. **Why Reciprocal Rank Fusion (RRF) over weighted linear combination?**
   RRF doesn't require score normalization (dense cosine vs. BM25 TF-IDF scores are on different scales). It's robust to outlier scores. The smoothing constant k=60 is from the original Cormack et al. 2009 paper.

4. **Why BGE-large-en-v1.5 + BGE-reranker-large?**
   Both from BAAI, top MTEB scores for open-source models. BGE has an important asymmetric encoding requirement — queries need the instruction prefix, documents don't.

5. **Why SQLite over Redis for conversation history?**
   SQLite is zero-config, file-based, permanent, and SQL-queryable. Redis is better for high-concurrency (100+ simultaneous users) and sub-millisecond access. SQLite is production-appropriate for single-instance deployments.

6. **Why chunk_size=512 with chunk_overlap=64?**
   512 chars ≈ 400-500 tokens for English text, matching BGE's context window. 64-char overlap (12.5%) prevents information loss at chunk boundaries without doubling storage.
