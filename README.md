# RAG NoSQL Pipeline

A production-grade Retrieval-Augmented Generation (RAG) system built on a NoSQL stack. Documents are chunked, embedded, and indexed into **Qdrant** (vector store) and **MongoDB** (metadata store), with **Redis** caching repeated queries. A multi-page **Streamlit** dashboard covers document management, an interactive query interface, analytics, and runtime configuration. A **FastAPI** layer exposes the same capabilities as a REST API.

---

## Architecture

```
                ┌─────────────────────────────────────────────────┐
                │                  Streamlit UI                   │
                │  Dashboard | Documents | Query | Analytics | Config │
                └──────────────────────┬──────────────────────────┘
                                       │
                         ┌─────────────▼────────────┐
                         │       FastAPI (REST)      │
                         │  /documents  /query       │
                         └──┬──────────┬─────────────┘
                            │          │
              ┌─────────────▼──┐  ┌────▼──────────┐
              │ Ingestion Stage│  │ Retrieval Stage│
              │                │  │                │
              │ parse → chunk  │  │ embed query    │
              │ embed → upsert │  │ hybrid search  │
              └────────┬───────┘  │ cross-encoder  │
                       │          │ reranking       │
           ┌───────────▼──────────▼──────┐
           │         NoSQL Layer         │
           │  Qdrant   MongoDB   Redis   │
           │  vectors  metadata  cache   │
           └─────────────────────────────┘
                            │
                   ┌────────▼────────┐
                   │ Generation Stage│
                   │  OpenAI GPT-4o  │
                   └─────────────────┘
```

**Key design decisions:**

- **Hybrid search with RRF** — dense embedding retrieval (BGE-large) combined with sparse BM25 keyword matching, fused via Reciprocal Rank Fusion. Hybrid consistently outperforms dense-only retrieval on out-of-domain queries.
- **Cross-encoder reranking** — a `ms-marco-MiniLM` cross-encoder rescores the top candidates post-retrieval, improving precision with ~30 ms overhead on CPU.
- **Local embeddings by default** — `BAAI/bge-large-en-v1.5` runs entirely on-device, removing API cost and latency from the hot path. Swap to OpenAI embeddings via `use_local_embeddings=false`.
- **Qdrant sparse vectors** — sparse vectors live in the same collection as dense vectors, eliminating the need for a separate keyword index.
- **Redis TTL cache** — repeated or near-identical queries skip the LLM and vector search entirely. Cache keys are SHA-256 hashes of the query + config fingerprint.

---

## Tech Stack

| Component | Technology |
|---|---|
| Vector store | Qdrant 1.12 |
| Document store | MongoDB 7.0 |
| Cache | Redis 7.4 |
| Embeddings | sentence-transformers (BGE-large-en-v1.5) |
| RAG orchestration | LangChain 0.3 |
| Language model | OpenAI GPT-4o |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| API | FastAPI 0.115 |
| UI | Streamlit 1.40 |
| Containerisation | Docker + Compose |
| Testing | pytest + fakeredis + mongomock |

---

## Getting Started

### Prerequisites

- Python 3.11+
- Docker and Docker Compose
- An OpenAI API key (or set `use_local_embeddings=true` to skip)

### 1. Clone and configure

```bash
git clone https://github.com/manpatell/rag-nosql-pipeline.git
cd rag-nosql-pipeline
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 2. Start backing services

```bash
docker compose -f docker/docker-compose.yml up -d qdrant mongodb redis
```

### 3. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4. (Optional) Load sample documents

```bash
python scripts/ingest_sample_data.py
```

### 5. Launch the Streamlit app

```bash
streamlit run app/Home.py
```

Open [http://localhost:8501](http://localhost:8501).

### 6. (Optional) Start the FastAPI backend

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

API docs at [http://localhost:8000/docs](http://localhost:8000/docs).

### Full stack via Docker Compose

```bash
# Requires OPENAI_API_KEY in .env
docker compose -f docker/docker-compose.yml up --build
```

---

## Project Structure

```
rag-nosql-pipeline/
├── src/
│   └── rag_pipeline/
│       ├── config.py              # Pydantic settings (env-driven)
│       ├── database/
│       │   ├── qdrant_store.py    # Dense + sparse search, upsert, delete
│       │   ├── mongo_store.py     # Document metadata, query audit log
│       │   └── redis_cache.py     # TTL-based query result cache
│       ├── embeddings/
│       │   └── encoder.py         # LocalEncoder (BGE) + OpenAIEncoder
│       ├── pipeline/
│       │   ├── ingestion.py       # Parse → chunk → embed → upsert
│       │   ├── retrieval.py       # Hybrid search + cross-encoder rerank
│       │   └── generation.py      # Context assembly + LLM call
│       └── utils/
│           ├── chunker.py         # Recursive and sentence chunking
│           └── logger.py          # structlog configuration
├── app/
│   ├── Home.py                    # Dashboard (metrics, system health)
│   └── pages/
│       ├── 1_Document_Management.py
│       ├── 2_Query_Interface.py
│       ├── 3_Analytics.py
│       └── 4_Configuration.py
├── api/
│   ├── main.py                    # FastAPI app + lifespan + health probes
│   ├── dependencies.py            # DI helpers (encoder cached via lru_cache)
│   └── routes/
│       ├── documents.py           # POST /ingest, GET /, DELETE /{id}
│       └── query.py               # POST /, GET /history, GET /stats
├── tests/
│   ├── conftest.py                # fakeredis + mongomock fixtures
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   └── test_generation.py
├── docker/
│   ├── Dockerfile                 # Streamlit app image
│   ├── Dockerfile.api             # FastAPI image
│   └── docker-compose.yml
├── scripts/
│   └── ingest_sample_data.py
└── configs/
    └── default.yaml
```

---

## Configuration

All settings are driven by environment variables (see `.env.example`). The `Settings` class in `src/rag_pipeline/config.py` uses `pydantic-settings` for validation and type coercion. A YAML defaults file (`configs/default.yaml`) documents the full option set.

Key parameters:

| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `BAAI/bge-large-en-v1.5` | HuggingFace model for local embeddings |
| `CHUNK_SIZE` | `512` | Target chunk size in characters |
| `CHUNK_OVERLAP` | `64` | Overlap between consecutive chunks |
| `RETRIEVAL_TOP_K` | `6` | Chunks retrieved per query |
| `HYBRID_SEARCH_ALPHA` | `0.5` | Dense weight in hybrid RRF fusion |
| `RERANK_TOP_N` | `3` | Chunks kept after cross-encoder reranking |
| `OPENAI_MODEL` | `gpt-4o` | Generation model |
| `REDIS_TTL` | `3600` | Cache TTL in seconds |

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe |
| `GET` | `/ready` | Readiness probe (checks all services) |
| `POST` | `/api/v1/documents/ingest` | Upload and ingest a document |
| `GET` | `/api/v1/documents/` | List all documents |
| `GET` | `/api/v1/documents/{id}` | Get document metadata |
| `DELETE` | `/api/v1/documents/{id}` | Delete document and its vectors |
| `POST` | `/api/v1/query/` | Ask a question |
| `GET` | `/api/v1/query/history` | Query history |
| `GET` | `/api/v1/query/stats` | Aggregate stats |

Full interactive docs: `http://localhost:8000/docs`

---

## Running Tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v --cov=src --cov-report=term-missing
```

No running services required — the test suite uses `fakeredis` and `mongomock` for in-process stubs, with `unittest.mock` patching Qdrant.

---

## Chunking Strategies

| Strategy | Best for | Notes |
|---|---|---|
| `recursive` | General text (default) | Splits on `\n\n`, `\n`, `.`, space |
| `sentence` | Formal prose, reports | Sentence-boundary aware, better coherence |

---

## Performance Notes

- **Embedding throughput**: BGE-large on CPU processes ~30 chunks/second. GPU (CUDA) reaches ~400 chunks/second.
- **Query latency (p50)**: hybrid retrieval ~15 ms, reranking ~25 ms, GPT-4o ~300–600 ms. Total end-to-end typically 400–700 ms.
- **Cache hit rate**: in production workloads with repeated question patterns, cache hit rates of 30–50% are common, reducing effective LLM cost proportionally.
- **Scaling Qdrant**: the default HNSW config (`m=16`, `ef_construct=200`) gives >99% recall at <10 ms for collections up to ~5M vectors. For larger collections, increase `m` and enable on-disk payload.

---

## License

MIT
