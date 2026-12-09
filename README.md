# RAG Engineering Lab

A hands-on LangChain / LangGraph lab: step-by-step lessons for building
Retrieval-Augmented Generation (RAG) systems, and a production-style FastAPI
service that puts the patterns together (model fallback, caching, security,
structured logging, metrics and LangSmith tracing). The lessons go from loaders,
chunking and embeddings up to hybrid search, contextual retrieval, and agentic,
graph and multimodal RAG.

Everything runs on **Google Gemini** with a **free** Google AI Studio API key: chat uses the
low-cost **"lite"** tier and embeddings use `gemini-embedding-001`. No OpenAI key is needed.

---

## Contents

- [Tech stack](#tech-stack)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Lessons (`src/lang_course/`)](#lessons-srclang_course)
- [Production API (`src/lang_course/project/`)](#production-api-srclang_courseproject)
- [Deployment (Docker / Render)](#deployment-docker--render)
- [Testing](#testing)
- [Model and cost policy](#model-and-cost-policy)
- [Security notes](#security-notes)
- [Known issues and roadmap](#known-issues-and-roadmap)
- [Adding a new lesson](#adding-a-new-lesson)

---

## Tech stack

| Area            | Tools                                                                 |
|-----------------|-----------------------------------------------------------------------|
| Language        | Python 3.12, managed with [uv](https://docs.astral.sh/uv/)            |
| LLM framework   | LangChain 1.x, LangGraph, LangChain Classic / Community / Experimental |
| Models          | Google Gemini (`langchain-google-genai`), free tier; OpenAI / OpenRouter optional |
| Vector stores   | Chroma, FAISS, PostgreSQL pgvector (Supabase)                         |
| Retrieval       | Dense vectors, BM25 (`rank-bm25`), hybrid / ensemble retrievers, contextual retrieval |
| Agentic / graph | LangGraph `StateGraph` (agentic RAG), NetworkX knowledge graphs (graph RAG) |
| API             | FastAPI, Uvicorn, SlowAPI (rate limiting), Pydantic Settings          |
| Observability   | LangSmith tracing, JSON structured logs, in-process metrics           |
| Deployment      | Docker, Docker Compose, Render blueprint                              |
| Testing         | pytest, unittest                                                      |

---

## Repository structure

```
Lang-course/
├── Docs/
│   └── RAG.pdf                     Sample PDF used by the document-loader lesson
├── src/lang_course/                Lesson package (run with `python -m lang_course.<folder>.<file>`)
│   ├── __init__.py                 Switches console output to UTF-8 (Windows) for every lesson
│   ├── common/
│   │   └── llm.py                  Shared get_model() / get_embeddings() helpers (read MODEL / EMBEDDING_MODEL)
│   ├── setup_check/
│   │   └── check_models.py         Verifies your API keys and model access
│   ├── document_loaders/
│   │   └── loaders.py              Load text files and PDFs into LangChain Documents
│   ├── debug/
│   │   └── text_spliters.py        Text splitters, chunk size and chunk overlap
│   ├── chunking/
│   │   ├── semantic_chunking.py    Embedding-based semantic chunking
│   │   ├── late_chunking.py        Early vs late chunking: keeping document context in chunk embeddings
│   │   └── advanced_rag.py         Multi-query, contextual compression, ensemble, parent-document retrieval
│   ├── embeddings/
│   │   └── embedding.py            Embedding basics, batching, cosine similarity
│   ├── caching/
│   │   └── embeddings.py           Gemini embeddings + cache-backed embeddings
│   ├── vector_db/
│   │   └── app.py                  Chroma and FAISS: similarity scores, metadata filtering
│   ├── pipeline/
│   │   └── rag.py                  End-to-end RAG chain, with and without source citations
│   ├── hybrid_search/
│   │   ├── hybrid_search.py        BM25 + vector ensemble retrieval
│   │   ├── final_prod.py           Production-style HybridRetriever class
│   │   └── cost_optimizing.py      Model routing, semantic caching, token budgets
│   ├── langsmith/
│   │   └── langsmith_setup.py      LangSmith tracing, named runs, trace metadata
│   ├── logs/
│   │   └── monitoring.py           JSON logging, metrics, instrumented Gemini chat + embeddings
│   ├── supabase/
│   │   ├── supabase_connection.py  Connect to Supabase Postgres + pgvector
│   │   └── production_example.py   RAGService on pgvector with Gemini
│   ├── retrieval/
│   │   ├── contextual_retrieval.py Contextual retrieval: LLM-written context prepended to each chunk
│   │   └── long_context_vs_rag.py  Cost of long-context prompting vs RAG, and a hybrid of both
│   ├── advance_rag/
│   │   ├── agentic_rag/
│   │   │   └── agentic_rag.py      LangGraph loop: retrieve → grade → rewrite query → generate / fallback
│   │   ├── graph_rag/
│   │   │   └── graph_rag.py        Knowledge graph (NetworkX), multi-hop queries, LLM entity extraction
│   │   └── multi_modal/
│   │       └── multimodal_rag.py   Vision-LLM document analysis and ColPali image-embedding pipeline
│   └── project/                    Production FastAPI service (its own uv project, see below)
│       ├── app/
│       │   ├── main.py             FastAPI app, lifespan, rate limiting, /chat /health /metrics /cache/stats
│       │   ├── config.py           Pydantic Settings, loaded from .env
│       │   ├── agent.py            LangGraph agent: primary → fallback → graceful error
│       │   ├── cache.py            TTL response cache (SHA-256 keys)
│       │   ├── security.py         Prompt-injection, PII masking, output validation
│       │   ├── monitoring.py       JSON logger + MetricsCollector
│       │   └── models.py           Request / response schemas
│       ├── tests/                  pytest suite + manual demos
│       ├── Dockerfile              API image (python:3.12-slim + uv, non-root, /health check)
│       ├── compose.yaml            `docker compose up` for local runs
│       ├── render.yaml             Render blueprint (free web service)
│       ├── README.Docker.md        Docker build / run / rebuild guide
│       ├── commands.txt            PowerShell commands for trying every endpoint by hand
│       ├── .dockerignore
│       ├── .gitignore
│       ├── .env.example            Template for the service's .env
│       ├── .python-version
│       ├── pyproject.toml          Service dependencies
│       └── uv.lock
├── .vscode/settings.json           Lets Pylance resolve the service's `app.*` imports
├── Dockerfile                      Same API image, built from the repo root (for hosts with no root-dir setting)
├── .dockerignore                   Keeps lessons, .venv and .env files out of the root build
├── .env.example                    Template for the lessons' .env
├── .gitignore                      Ignores .venv, __pycache__ and every .env
├── .python-version                 3.12
├── README.md                       This file
├── pyproject.toml                  Lesson dependencies
└── uv.lock
```

`project/main.py`, `project/readme.md` and `project/tests/test_api.py` are empty placeholders
(see [Known issues](#known-issues-and-roadmap)).

The repo contains **two separate uv projects**, each with its own virtual environment and `.env`:

| Project      | Root                        | `.env` location                 | Used for              |
|--------------|-----------------------------|---------------------------------|-----------------------|
| Lessons      | `Lang-course/`              | `Lang-course/.env`              | Everything in `src/lang_course/*` except `project/` |
| Production API | `src/lang_course/project/` | `src/lang_course/project/.env` | The FastAPI service   |

---

## Quick start

**Prerequisites:** Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/), and a
Google AI Studio (Gemini) API key.

```bash
git clone https://github.com/som0121/RAG-engineering-lab.git
cd RAG-engineering-lab

# 1. Lessons
uv sync
cp .env.example .env                        # Windows: copy .env.example .env
#   → set GOOGLE_API_KEY in .env
uv run python -m lang_course.setup_check.check_models

# 2. Production API
cd src/lang_course/project
uv sync
cp .env.example .env                        # Windows: copy .env.example .env
#   → set GOOGLE_API_KEY in .env
uv run pytest
uv run uvicorn app.main:app --reload --reload-dir app   # serves on http://127.0.0.1:8000
```

Always run code through `uv run`. Plain `python` uses your system interpreter, which
doesn't have the project's packages.

---

## Configuration

Both `.env` files are gitignored. Never commit real keys; only the `.env.example` templates are tracked.

### Lessons: `Lang-course/.env`

| Variable                | Required | Default / example                    | Purpose                                             |
|-------------------------|----------|--------------------------------------|-----------------------------------------------------|
| `GOOGLE_API_KEY`        | yes      | —                                    | Gemini chat and embedding models                    |
| `MODEL`                 | yes      | `google_genai:gemini-3.5-flash-lite` | Chat model for `common/llm.py`, as `provider:model` |
| `EMBEDDING_MODEL`       | yes      | `google_genai:gemini-embedding-001`  | Embedding model for `common/llm.py`                 |
| `LANGSMITH_TRACING`     | no       | `false`                              | Turn on LangSmith tracing                           |
| `LANGSMITH_API_KEY`     | no       | —                                    | LangSmith key                                       |
| `LANGSMITH_PROJECT`     | no       | `lang-course`                        | LangSmith project name                              |
| `USER_AGENT`            | no       | `lang-course/0.1`                    | Sent by `WebBaseLoader`                             |
| `SUPABASE_DATABASE_URL` | for `supabase/` | `postgresql+psycopg://…`      | Supabase Postgres connection string                 |

`common/llm.py` also supports `openrouter:<model>` names (these need `OPENROUTER_API_KEY`), and any
other `init_chat_model` provider whose key you set.

### Production API: `src/lang_course/project/.env`

| Variable             | Required | Default                          | Purpose                                     |
|----------------------|----------|----------------------------------|---------------------------------------------|
| `GOOGLE_API_KEY`     | yes      | —                                | Gemini key (validated at startup)           |
| `PRIMARY_MODEL`      | no       | `gemini-3.5-flash-lite`          | First model the agent tries                 |
| `FALLBACK_MODEL`     | no       | `gemini-3.1-flash-lite`          | Used if the primary model fails             |
| `LANGSMITH_TRACING`  | no       | `true`                           | LangSmith tracing                           |
| `LANGSMITH_API_KEY`  | no       | —                                | LangSmith key                               |
| `LANGSMITH_PROJECT`  | no       | `production-api`                 | LangSmith project                           |
| `LANGSMITH_ENDPOINT` | no       | `https://api.smith.langchain.com`| LangSmith endpoint                          |
| `APP_ENV`            | no       | `development`                    | `production` enables `Settings.is_production` |
| `LOG_LEVEL`          | no       | `INFO`                           | Log level                                   |
| `RATE_LIMIT`         | no       | `20/minute`                      | SlowAPI rate limit                          |
| `CACHE_TTL_SECONDS`  | no       | `300`                            | Response cache TTL                          |
| `MAX_RETRIES`        | no       | `3`                              | Agent retry budget                          |

---

## Lessons (`src/lang_course/`)

Run each lesson from the repo root:

```bash
uv run python -m lang_course.<folder>.<file>      # e.g. lang_course.pipeline.rag
```

Every lesson runs on the free Gemini key. **Chat** means `MODEL` and **Embeddings** means
`EMBEDDING_MODEL`, both read through `common/llm.py`. **Gemini (fixed)** lessons name the Gemini
model in their own code.

| # | Module | What it covers | Models |
|---|--------|----------------|--------|
| 1 | `setup_check.check_models` | Checks that your chat and embedding models respond (OpenAI / Claude checks are skipped without their keys) | Chat + Embeddings |
| 2 | `document_loaders.loaders` | `TextLoader`, `PyPDFLoader` on `Docs/RAG.pdf` | — |
| 3 | `debug.text_spliters` | Recursive splitting, chunk size, why overlap matters | — |
| 4 | `embeddings.embedding` | Single and batch embeddings, cosine similarity ranking | Embeddings |
| 5 | `caching.embeddings` | Similarity search, `CacheBackedEmbeddings` | Gemini (fixed) |
| 6 | `vector_db.app` | Chroma and FAISS, scored search, metadata filters | Embeddings |
| 7 | `chunking.semantic_chunking` | `SemanticChunker` compared with fixed-size chunks | Embeddings |
| 8 | `chunking.late_chunking` | Early vs late chunking, similarity with and without document context | Embeddings |
| 9 | `pipeline.rag` | Full RAG chain (LCEL), answers with source citations | Chat + Embeddings |
| 10 | `chunking.advanced_rag` | Multi-query, contextual compression, ensemble, parent-document retrievers | Chat + Embeddings |
| 11 | `hybrid_search.hybrid_search` | BM25 vs vector vs hybrid `EnsembleRetriever` | Embeddings |
| 12 | `hybrid_search.final_prod` | Reusable `HybridRetriever` class (weighted RRF) | Embeddings |
| 13 | `hybrid_search.cost_optimizing` | Model routing (`gemini-3.5-flash-lite` → `gemini-3.5-flash`), caching, token budgets | Chat |
| 14 | `langsmith.langsmith_setup` | Tracing, named runs, metadata and tags | Chat |
| 15 | `logs.monitoring` | JSON logs, metrics, an instrumented LLM + embeddings wrapper | Gemini (fixed) |
| 16 | `supabase.supabase_connection` | Connect to Supabase and check pgvector | Gemini (fixed) |
| 17 | `supabase.production_example` | `RAGService`: ingest, retrieve with a score threshold, answer | Gemini (fixed) |
| 18 | `retrieval.contextual_retrieval` | Contextual retrieval: add LLM-written context to chunks before embedding | Gemini (fixed) |
| 19 | `retrieval.long_context_vs_rag` | Token cost of long context vs RAG, plus a retrieve-then-load-full-doc hybrid | Chat + Embeddings |
| 20 | `advance_rag.agentic_rag.agentic_rag` | LangGraph agentic RAG: grade documents, rewrite the query, retry, fall back | Chat + Embeddings |
| 21 | `advance_rag.graph_rag.graph_rag` | Knowledge graphs, multi-hop questions, LLM entity / relationship extraction | Chat |
| 22 | `advance_rag.multi_modal.multimodal_rag` | Why text extraction fails on tables and charts, vision-LLM answers, ColPali pipeline | Chat (vision) |

The ColPali code in lesson 22 is printed as a reference implementation, not run: it needs a GPU and
`colpali-engine`. Its answering step sends page images to Gemini.

On the free tier, `gemini-embedding-001` allows **100 embedding requests per minute**. Running many
lessons back to back can hit it (`429 RESOURCE_EXHAUSTED`); wait about 30 seconds and rerun.

---

## Production API (`src/lang_course/project/`)

A FastAPI service that wraps a LangGraph agent with the reliability, security and
observability layers a production LLM endpoint needs.

### Request flow

```mermaid
flowchart LR
    C[Client] --> RL[Rate limiter<br/>SlowAPI]
    RL --> SEC[SecurityPipeline<br/>injection check · PII mask]
    SEC --> CA{ResponseCache<br/>hit?}
    CA -- yes --> R[Response]
    CA -- no --> AG[productionAgent<br/>LangGraph]
    AG --> OUT[Output validation]
    OUT --> CA2[Cache store]
    CA2 --> R
    AG -. traces .-> LS[(LangSmith)]
    AG -. metrics/logs .-> MON[MetricsCollector<br/>JSON logs]
```

### Agent graph (`app/agent.py`)

```mermaid
flowchart LR
    S((START)) --> P[process<br/>PRIMARY_MODEL]
    P -- success --> E((END))
    P -- failure --> F[fallback<br/>FALLBACK_MODEL]
    F -- success --> E
    F -- failure --> X[error<br/>graceful message]
    X --> E
```

`productionAgent.invoke(message)` returns
`{"response": str, "model_used": "primary" | "fallback" | "error_handler", "error": str | None}`.
The response is always plain text: `.text` flattens Gemini's content blocks into a string.

### Components

| Module | Responsibility |
|--------|----------------|
| `main.py` | Creates the `FastAPI` app. `lifespan()` builds the shared components on startup and logs a metrics summary on shutdown. Defines the routes, the SlowAPI limiter, and the 429 / 500 exception handlers. |
| `config.py` | `Settings` (pydantic-settings) reads `.env`. Cached by `get_settings()`. |
| `agent.py` | LangGraph state machine with `ChatGoogleGenerativeAI` primary and fallback models, traced with `@traceable`. |
| `cache.py` | `ResponseCache`: in-memory TTL cache keyed by the SHA-256 of the normalized query, with hit/miss stats. |
| `security.py` | `InputSanitizer` (prompt-injection patterns), `PIIDetector` (email, phone, SSN, card, IP masking), `OutputValidator` (blocks leaked secrets / harmful text), combined in `SecurityPipeline`. |
| `monitoring.py` | `JSONFormatter`, `get_logger()`, `RequestTimer` (per-request latency), `MetricsCollector` (requests, errors, latency, tokens, cache hit rate). |
| `models.py` | `ChatRequest`, `ChatResponse`, `HealthResponse`, `MetricsResponse`, `ErrorResponse`. |

### Running

```bash
cd src/lang_course/project
uv run uvicorn app.main:app --reload --reload-dir app   # dev
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2   # prod-style
```

`--reload-dir app` makes the dev server watch only your code. Without it, `--reload`
also watches `.venv`, and the server restarts (sometimes with a `KeyboardInterrupt` /
`BrokenPipeError` traceback) whenever `uv` installs or updates packages.

If your terminal shows `(lang-course)` in the prompt, the lessons' venv is active and
`uv` prints a `VIRTUAL_ENV ... does not match` warning. Run `deactivate` first; `uv run`
always uses this project's own `.venv`.

Startup logs are JSON, for example:

```json
{"level": "INFO", "message": "Starting production API...", "environment": "development", "primary_model": "gemini-3.5-flash-lite", "tracing_enabled": true}
```

Interactive API docs are served at `http://127.0.0.1:8000/docs`.

### Endpoints

| Method | Path | Rate limited | Returns |
|--------|------|--------------|---------|
| `POST` | `/chat` | yes (`RATE_LIMIT`, per client IP) | `ChatResponse` |
| `GET` | `/health` | no | `HealthResponse`: environment plus the status of the agent, cache (with hit/miss stats) and security pipeline |
| `GET` | `/metrics` | no | `MetricsResponse`: totals, error rate, average latency, token estimates, cache hit rate |
| `GET` | `/cache/stats` | no | Response cache `hits`, `misses`, `hit_rate` and `cached_entries` |

**`POST /chat`**

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is LangGraph?", "thread_id": "demo"}'
```

```json
{
  "response": "LangGraph is ...",
  "thread_id": "demo",
  "model_used": "primary",
  "cached": false,
  "processing_time_ms": 812.4,
  "timestamp": "2026-10-31T13:24:33.249179+00:00"
}
```

`model_used` is `primary`, `fallback`, `error_handler` (both models failed) or `cache`.
The agent call runs in a threadpool so it doesn't block the event loop. The `error_handler`
fallback reply is never cached and counts as an error in `/metrics`. Token counts are
estimated at about 1.3 tokens per word.

**Error responses**

| Status | When | Body |
|--------|------|------|
| `400` | Input blocked by the prompt-injection check | `{"detail": "Your message was blocked by our security filters."}` |
| `422` | Invalid body (for example an empty `message` or one over 1000 characters) | FastAPI validation error |
| `429` | Client exceeded `RATE_LIMIT` | `ErrorResponse`: `{"error": "Rate limit exceeded", "detail": "Too many requests: 20 per 1 minute. ..."}` |
| `500` | Agent invocation or any other unhandled error | `{"detail": ...}` or `ErrorResponse`, never a stack trace |

`src/lang_course/project/commands.txt` has PowerShell commands that exercise every endpoint, including
PII masking, prompt-injection blocking, input validation and the rate limit.

---

## Deployment (Docker / Render)

The API ships as one Docker image: `python:3.12-slim` with `uv`, runtime dependencies only,
run by uvicorn as a non-root user, with a health check on `/health`. The container reads its
settings from `.env`, which is never copied into the image.

```bash
cd src/lang_course/project
docker compose up --build -d     # build and start on http://localhost:8000
docker compose ps                # "healthy" about 20 s after start
docker compose down
```

See [`README.Docker.md`](src/lang_course/project/README.Docker.md) for logs, rebuilds and what's in the image.

| File | Build context | Use it when |
|------|---------------|-------------|
| `src/lang_course/project/Dockerfile` | `src/lang_course/project/` | Local `docker compose`, and Render via `render.yaml` |
| `Dockerfile` (repo root) | repo root | A host that always builds from the repo root. Same image; keep the two in sync |

**Render:** New → Blueprint → this repo, with Blueprint Path `src/lang_course/project/render.yaml`.
It deploys a free web service that redeploys only when `src/lang_course/project/**` changes. Set
`GOOGLE_API_KEY` and `LANGSMITH_API_KEY` in the Render dashboard; never commit them.

---

## Testing

```bash
cd src/lang_course/project
uv run pytest -q                 # 18 tests: 4 agent + 14 security
uv run python -m tests.test_cache   # manual cache walkthrough
```

| File | Type | Covers |
|------|------|--------|
| `tests/test_agent.py` | pytest (4) | Primary success, fallback on failure, both models failing, message passing (models mocked, no API calls) |
| `tests/test_security.py` | pytest (14) | Injection detection, PII detection and masking, output validation, full pipeline |
| `tests/test_cache.py` | manual script | Cache miss, hit, TTL expiry, stats |
| `tests/demo_monitoring.py` | manual script | Logger and metrics output |
| `tests/langsmith_connection.py` | manual script | Checks that LangSmith tracing works: `uv run python tests/langsmith_connection.py` |

The agent tests mock the LLMs, so they run offline and need no API key.

---

## Model and cost policy

- **Gemini only, free tier.** Chat uses `gemini-3.5-flash-lite`; the API falls back to `gemini-3.1-flash-lite`.
  Embeddings use `gemini-embedding-001`. The only exception is the "expensive" model in the
  `cost_optimizing` routing demo, `gemini-3.5-flash`, which is also on the free tier.
- One provider key per environment (`GOOGLE_API_KEY`). There are no OpenAI, OpenRouter or Anthropic keys in the default setup.
- `common/llm.py` falls back to the same Gemini models if `MODEL` / `EMBEDDING_MODEL` are missing from `.env`.
- To change models, edit `PRIMARY_MODEL` / `FALLBACK_MODEL` or `MODEL` / `EMBEDDING_MODEL` in the relevant `.env`, not the code.
- Lesson code reads replies with `.text`, not `.content`: Gemini can return a list of content blocks,
  and `.text` always gives a plain string.
- The lite Gemini models use fixed sampling settings, so they ignore `temperature` and log a
  harmless `UserWarning` saying so.
- Changing the **embedding** model makes existing vectors (for example in Supabase) incompatible. Re-ingest after any change.

---

## Security notes

- `.env` files are gitignored. Commit only `.env.example` with placeholder values.
- If a key is ever pasted somewhere public (a chat, an issue, a log), revoke it and generate a new one.
- `SecurityPipeline` is built so that input is checked and sanitized before it reaches the model, and output is validated before it's returned. It's created at startup and called by `POST /chat` on every request.
- PII (email, phone, SSN, card number, IP address) is masked before text reaches the model.

---

## Known issues and roadmap

- [x] **API routes**: `POST /chat`, `GET /health`, `GET /metrics` added, with SlowAPI rate limiting.
- [ ] **`tests/test_api.py`**: still empty. Add route tests with `TestClient` and a mocked agent.
- [x] **`app/models.py`**: `ChatResponse.timestamp` is now an ISO-8601 UTC string (`timezone` was missing from the imports).
- [x] **`supabase/` lessons**: `langchain-postgres` added to `pyproject.toml`.
- [x] **OpenAI-based lessons**: every lesson now uses `common.llm.get_model()` / `get_embeddings()` or a fixed Gemini model, so all of them run on a free `GOOGLE_API_KEY`.
- [x] **Windows console crashes**: lessons that print arrows or box-drawing characters crashed with `UnicodeEncodeError`; `lang_course/__init__.py` now switches output to UTF-8.
- [x] **`retrieval/long_context vs rag.py`** renamed to `long_context_vs_rag.py`, so it can be run with `python -m`.
- [x] **`networkx`** added to `pyproject.toml` for the graph RAG lesson.
- [x] **`embeddings/embedding.py`** and **`hybrid_search/hybrid_search.py`**: fixed crashes in the similarity ranking and the hybrid retriever test.
- [ ] `src/lang_course/project/main.py` and `src/lang_course/project/readme.md` are empty placeholders.
- [x] **Agentic RAG duplicate documents**: the vector store is now passed through LangGraph's `config` (a store put in the state was dropped, so each retrieval rebuilt it and added copies), and sample documents have stable IDs. The router now decides on the best grade instead of the average, so one relevant document is enough to answer.

---

## Adding a new lesson

1. Create a folder under `src/lang_course/` with a `.py` file in it.
2. Use the shared helpers so the lesson follows `.env`:
   ```python
   from lang_course.common.llm import get_model, get_embeddings
   llm = get_model()            # uses MODEL
   embeddings = get_embeddings()  # uses EMBEDDING_MODEL
   ```
3. Put the demo code behind `if __name__ == "__main__":` and run it with
   `uv run python -m lang_course.<folder>.<file>`.
4. Add a row to the [Lessons](#lessons-srclang_course) table.

---

**Author:** Som Sundar Parashar
