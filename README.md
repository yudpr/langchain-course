# LangChain Course — RAG Notes and a Production-Style API

This repository is learning material from a hands-on LangChain course, plus a small production-style service built to practice the ideas in a real structure.

- **Concept scripts** at the root isolate one topic each — loading, splitting, embeddings, vector stores, retrieval, hybrid search, cost control, monitoring.
- **`production-api/`** is a FastAPI + LangGraph service that combines security, caching, rate limiting, retries, metrics, and tracing into one deployable app.
- **`assets/`** holds the course diagrams referenced by the topics.

The scripts are demos, not application code. The `production-api` is a practice implementation, not a deployed product.

## What each script covers

| Area | Files |
| --- | --- |
| Getting started | `main.py` — model invocation and environment setup |
| Loading | `document_loaders.py` — text and PDF loaders |
| Splitting | `text_splitters.py`, `semantic_chunking.py`, `prod_ready_chunking.py` |
| Embeddings | `embeddings_deep.py` — embedding behavior and similarity |
| Vector stores | `vector_stores_chromadb.py` — Chroma setup and querying |
| RAG pipelines | `rag_pipeline.py`, `advanced_rag.py` |
| Hybrid search | `prod_hybrid_search.py`, `final_prod_hybrid_search.py` — BM25 + vector retrieval |
| Cost control | `cost_optimization.py` — caching and request-cost strategies |
| Observability | `monitoring.py`, `langsmith_setup.py` |
| Supabase | `01_supabase_connection.py`, `02_supabase_prod_example.py` — `PGVector` with Postgres |

## production-api

A FastAPI application that wires the course concepts together behind one service:

| Endpoint | Purpose |
| --- | --- |
| `POST /chat` | Run the LangGraph agent, with sanitization, caching, and rate limiting |
| `GET /health` | Liveness and component checks |
| `GET /metrics` | Request, error, latency, cache, and token counters |
| `GET /cache/stats` | Cache hit/miss statistics |

What's implemented:

- **Security pipeline** — input sanitization, PII masking, and output validation
- **Response cache** — TTL-based, keyed by the sanitized message, so repeated questions skip the model call
- **Rate limiting** — `slowapi`, default `20/minute`
- **Resilient agent** — LangGraph agent with retries and a fallback model
- **Observability** — structured logging, metrics collection, and optional LangSmith tracing
- **Tests** — 55 tests across 5 files (`test_api`, `test_agent`, `test_cache`, `test_monitoring`, `test_security`) using `unittest.mock` and FastAPI's `TestClient`
- **Packaging** — Dockerfile running as a non-root user, with a `/health` healthcheck, and a Compose file

## Tech stack

Python 3.12, FastAPI, LangChain / LangGraph, LangSmith, OpenAI and DeepSeek models, Chroma, Supabase `pgvector`, slowapi, uv, Docker.

## Getting started

### Prerequisites

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- API keys for the scripts you want to run (OpenAI, DeepSeek, LangSmith, Supabase)

### Install

```bash
cp .env.example .env   # then fill in the keys you need
uv sync
```

### Run a concept script

```bash
uv run main.py
uv run rag_pipeline.py
```

### Run the API

```bash
cd production-api
uv run uvicorn app.main:app --reload
# http://localhost:8000/docs
```

The app loads settings from the repository-level `.env`. `OPENAI_API_KEY` is required; LangSmith tracing is optional and controlled by the `PROD_API_*` variables.

### Run the tests

`pytest` is not declared in `pyproject.toml`, so run it through uv without adding a dependency:

```bash
cd production-api
uv run --with pytest pytest
```

The tests mock the security pipeline, cache, agent, and metrics, so they do not call external APIs.

### Docker

```bash
cd production-api
docker compose up --build
```

## Environment variables

| Variable | Used by | Description |
| --- | --- | --- |
| `OPENAI_API_KEY` | Scripts, API | Embeddings and chat model |
| `DEEPSEEK_API_KEY` | Scripts | Alternative chat model |
| `LANGSMITH_API_KEY` | Scripts, API | Tracing |
| `LANGSMITH_ENDPOINT` | Scripts, API | LangSmith region endpoint |
| `LANGSMITH_TRACING` | Scripts | Global tracing default (`false` for demos) |
| `LANGSMITH_PROJECT` | Scripts | Project name for traces |
| `SUPABASE_DATABASE_URL` | Supabase scripts | Postgres connection string with `pgvector` |
| `PROD_API_LANGSMITH_TRACING` | API | Overrides the global tracing flag |
| `PROD_API_LANGSMITH_PROJECT` | API | Trace project for the API |
| `APP_ENV` | API | `development` or `production` |
| `LOG_LEVEL` | API | Log verbosity |
| `RATE_LIMIT` | API | Requests per window, e.g. `20/minute` |
| `CACHE_TTL_SECONDS` | API | Response cache TTL |
| `MAX_RETRIES` | API | Agent retry count |

## Status and limitations

- This is course material and experimentation, not a shipped product.
- The concept scripts depend on paid API keys and are not covered by tests.
- The API's tests use mocks; no live-model integration tests exist yet.
- There is no CI pipeline and the service is not deployed.
