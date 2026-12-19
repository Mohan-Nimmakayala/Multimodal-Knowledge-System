# Multimodal Knowledge Intelligence System

A local-first, conversation-centric multimodal AI knowledge assistant that ingests PDF, DOCX, TXT, PNG, and JPEG documents, indexes structure-aware text, OCR, and visual diagram content, retrieves relevant evidence via hybrid dense + lexical search, and generates source-grounded answers with clickable citations and original-document previews.

---

## A. Project Overview

The **Multimodal Knowledge Intelligence System** enables users to upload documents and images, organize chats independently or inside optional workspaces, and ask natural-language questions grounded strictly in their uploaded material.

Implemented capabilities:
- **Document Ingestion & Extraction:** PDF (PyMuPDF), DOCX (`python-docx`), TXT/Markdown, and PNG/JPG/JPEG (Tesseract OCR + Gemini/Groq Vision).
- **Indexing:** Structure-aware chunking, Sentence-Transformers embeddings, persistent ChromaDB vector storage, and BM25S lexical indexing.
- **Hybrid Retrieval & Grounding:** Dense + BM25S + Reciprocal Rank Fusion (RRF), Cross-Encoder reranking, evidence relevance gating, `[C#]` citation validation, and `insufficient_evidence` abstention.
- **Interactive UI:** React + Vite chat-first interface with source previews and retrieval/provider diagnostics.

*Future possibilities (not yet exposed in the React UI or multi-tenant production):* dedicated Knowledge Graph/Analytics UI dashboards, multi-user authentication/RBAC, and horizontally scaled shared storage.

---

## B. Key Features

- **Multimodal Document Support:** PDF, DOCX, TXT, PNG, and JPG/JPEG ingestion (max `20 MB` per file).
- **OCR & Vision Analysis:** Tesseract OCR for readable text in images plus Gemini/Groq multimodal Vision analysis for diagrams, flowcharts, and infographics.
- **Hybrid Search & Reranking:** Dense vector search (`sentence-transformers/all-MiniLM-L6-v2` + ChromaDB), BM25S lexical search, RRF fusion, and Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L6-v2`).
- **Grounded Question Answering:** Strict evidence-only prompting, `[C#]` citation validation, and automatic abstention (`insufficient_evidence`) when documents lack supporting evidence.
- **Conversation-Centric Organization:**
  - **All chats (Standalone Conversations):** Each standalone conversation owns an isolated private **Conversation Library**.
  - **Optional Workspaces:** Related conversations can be grouped under a workspace and share that workspace's **Workspace Library**.
  - **Conversation Movement:** Move standalone conversations into a workspace (with explicit document-merge confirmation) or detach workspace conversations back to standalone scope.
- **Four Response Styles:** `Balanced`, `Concise`, `Detailed`, and `Structured` — applied consistently across primary and fallback providers.
- **Gemini Primary & Groq Automatic Failover:** Google Gemini (`GEMINI_MODEL`) as primary provider with automatic failover to Groq (`GROQ_TEXT_MODEL`, `GROQ_VISION_MODEL`) on eligible failures (`missing_credentials`, `401`/`403`, `429`, `5xx`, timeout, connection error, malformed JSON).
- **Source Previews & Diagnostics:** Page-level PDF image previews, DOCX/TXT section/table/line previews, image previews, and expandable retrieval/provider diagnostics.

---

## C. Technology Stack

- **Backend:** Python 3.12, FastAPI, Uvicorn, Pydantic, `python-dotenv`, `requests`, PyMuPDF, `python-docx`, `pytesseract`, Pillow.
- **Retrieval & AI/ML:** Sentence-Transformers (`all-MiniLM-L6-v2`), ChromaDB, BM25S, Cross-Encoder (`ms-marco-MiniLM-L6-v2`), Tesseract OCR, Google Gemini API (OpenAI-compatible endpoint), Groq API.
- **Frontend:** React 19, Vite 6, JavaScript (ES modules / JSX), Tailwind CSS v4, shadcn/ui (Radix UI + CVA), Lucide React, `react-markdown`, `remark-gfm`, `rehype-highlight`, Vitest + React Testing Library.

---

## D. Architecture

```mermaid
flowchart LR
    U[User] --> FE[React + Vite Frontend]
    FE -->|/api/*| API[FastAPI Backend]
    API --> SCOPE[Canonical Conversation & Scope Resolution]
    SCOPE --> RET[Hybrid Retrieval: ChromaDB + BM25S + RRF + Reranker]
    RET --> GATE[Evidence Gate]
    GATE -->|Sufficient| QA[Grounded AnswerGenerator]
    GATE -->|Insufficient| ABSTAIN[Grounded Abstention]
    QA --> ROUTER{Provider Router}
    ROUTER -->|Primary| GEM[Gemini API]
    ROUTER -->|Eligible Failure| GROQ[Groq API]
    GEM --> CITE[Citation Validation & Response]
    GROQ --> CITE
```

**Document Processing Flow:**

```text
Document Upload -> Validation & Storage -> Extraction / Tesseract OCR / Vision
-> Structure-Aware Chunking -> Sentence-Transformers Embeddings
-> ChromaDB + BM25S Index -> Hybrid Retrieval -> Evidence Validation -> Cited Answer
```

---

## E. Repository Structure

```text
├── backend/
│   ├── config.py                    # Project-root .env loading and runtime configuration
│   ├── runtime_health.py            # Startup storage and provider readiness checks
│   ├── api/
│   │   ├── main.py                  # FastAPI app, CORS, lifespan, exception handlers
│   │   ├── schemas.py               # Pydantic request/response schemas
│   │   ├── dependencies/            # RuntimeResourceManager & session storage
│   │   └── routers/                 # health, workspaces, conversations, documents, sources, chat
│   └── src/
│       ├── ingestion/               # Validation, PDF/DOCX/TXT extraction, OCR, Vision
│       ├── processing/              # Text cleaning & structure-aware chunking
│       ├── indexing/                # Embeddings & ChromaDB vector stores
│       ├── retrieval/               # Dense, BM25S, hybrid RRF, reranker, evidence gate
│       ├── qa/                      # AnswerGenerator, gemini_client, groq_client, provider_router
│       ├── services/                # Workspace, conversation, library, migration, preview, QA
│       ├── knowledge_graph/         # SQLite GraphStore, extractor, builder, query planner
│       ├── agentic_rag/             # Bounded agentic RAG planner & assessor
│       └── analytics/               # Local SQLite telemetry & evaluation store
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js               # Proxies /api -> http://127.0.0.1:8000
│   └── src/
│       ├── App.jsx
│       ├── contexts/AppContext.jsx  # Authoritative scope & race-safe conversation state
│       ├── lib/api.js               # Fetch API client
│       └── components/              # ui/, layout/, sidebar/, chat/, library/, sources/
├── tests/                           # Backend unit & FastAPI integration test suite
├── sample_data/                     # Synthetic sample documents for testing
├── deployment/                      # Deployment notes (see Deployment Readiness)
├── .env.example                     # Backend environment variable template (no secrets)
└── requirements.txt                 # Python dependencies
```

---

## F. Prerequisites

- **Python:** 3.12+ (verified on Python 3.12.10)
- **Node.js & npm:** Node.js 20+ and npm (verified on Node v24.18.0, npm 11.18.0)
- **Tesseract OCR:** Installed and available on `PATH` (or configured via `TESSERACT_CMD`) for PNG/JPEG text extraction

---

## G. Local Installation and Setup

### 1. Backend Environment (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Frontend Dependencies

```powershell
cd frontend
npm install
```

### 3. Environment File

Copy `.env.example` to `.env` in the **repository root** and populate your backend credentials. Optionally copy `frontend/.env.example` to `frontend/.env` if overriding `VITE_API_BASE_URL`.

---

## H. Environment Variables

Provider API keys are **backend-only** and must never be placed in `frontend/.env` or any `VITE_*` variable. Refer to `.env.example` for all supported variables:

| Variable | Description | Example / Default |
|---|---|---|
| `GEMINI_API_KEY` | Google Gemini API key (backend-only) | `your_gemini_api_key` |
| `GEMINI_MODEL` | Primary Gemini model identifier | `gemini-3.6-flash` |
| `GROQ_API_KEY` | Groq API key for automatic fallback (backend-only) | `your_groq_api_key` |
| `GROQ_BASE_URL` | Groq OpenAI-compatible base URL | `https://api.groq.com/openai/v1` |
| `GROQ_TEXT_MODEL` | Groq fallback text model | `openai/gpt-oss-20b` |
| `GROQ_VISION_MODEL` | Groq fallback vision model | `qwen/qwen3.8-27b` |
| `LLM_PRIMARY_PROVIDER` | Primary LLM provider | `gemini` |
| `LLM_FALLBACK_PROVIDER` | Secondary fallback provider | `groq` |
| `LLM_FAILOVER_ENABLED` | Enable automatic primary-to-fallback failover | `true` |
| `APP_PROFILE` | Storage profile (`local` or `community_cloud`) | `local` |
| `APP_DATA_DIR` | Root directory for runtime data | `data` |
| `ENABLE_IMAGE_VISION` | Enable multimodal Vision analysis on images | `true` |
| `CORS_ALLOWED_ORIGINS` | Allowed frontend origins | `http://localhost:5173,http://127.0.0.1:5173` |
| `SESSION_COOKIE_NAME` | Session cookie name (when `APP_PROFILE=community_cloud`) | `mkis_session` |
| `SESSION_COOKIE_SECURE` | Set `true` behind HTTPS in production | `false` |
| `SESSION_COOKIE_SAMESITE` | Cookie `SameSite` policy | `lax` |
| `TESSERACT_CMD` | Optional path to `tesseract` executable | *(empty if on PATH)* |

*Note:* Actual model availability and request quotas depend on your Gemini and Groq accounts.

---

## I. Running the Application

Start the backend and frontend in two separate terminals:

**Terminal 1 — FastAPI Backend (from repository root):**

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --reload --host 127.0.0.1 --port 8000
```

**Terminal 2 — React + Vite Frontend:**

```powershell
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

- **Frontend URL:** http://127.0.0.1:5173
- **Backend Health Check:** http://127.0.0.1:8000/api/health
- **Interactive OpenAPI Docs:** http://127.0.0.1:8000/docs

---

## J. Data Storage and Migration

- **Runtime Root (`APP_DATA_DIR`, default `data/`):**
  - `uploads/` — Stored original uploaded files.
  - `document_versions/` — Versioned document snapshots.
  - `visual_analysis/` — JSON sidecars for multimodal image analysis.
  - `conversations/` — Per-conversation JSON files and `index.json`.
  - `workspace_manifest.json` — Workspace registry (`schema_version: phase4_v1`).
  - `library_manifest.json` — Indexed document metadata, `chunk_count`, `indexed_at`, and `index_status`.
  - `vector_store/` — Persistent ChromaDB collection (`knowledge_base`).
  - `lexical_index/` — Synchronized BM25S index artifacts.
  - `knowledge_graph/` and `analytics/` — Optional SQLite stores.
- **Phase 4 Automatic Migration (`backend/src/services/migration_service.py`):**
  - On startup/request resolution, legacy `stage14_v1` manifests containing `collections` are idempotently backed up under `APP_DATA_DIR/migrations/backup_stage14_<timestamp>/` and migrated to `phase4_v1` (preserving workspaces, conversation IDs, messages, and merging collection-scoped documents into their parent workspace's shared library).
  - Always back up `APP_DATA_DIR` before manual migration or destructive operations.
- **Persistence & Scaling Warning:** An ephemeral filesystem is unsuitable because uploaded files, manifests, ChromaDB, and BM25S data will be lost on restart. The current file-locking, SQLite, and local-index architecture is **single-instance**; multi-instance horizontal scaling has not been validated.

---

## K. API Overview

Interactive OpenAPI documentation is available at `/docs` when the backend is running.

- `GET /api/health` — Storage readiness and safe Gemini/Groq configuration booleans.
- `GET /api/workspaces`, `POST /api/workspaces`, `PATCH /api/workspaces/{workspace_id}`, `DELETE /api/workspaces/{workspace_id}` — Optional workspace CRUD (non-empty deletion guard).
- `GET /api/conversations`, `POST /api/conversations`, `GET /api/conversations/{conversation_id}`, `PATCH /api/conversations/{conversation_id}`, `DELETE /api/conversations/{conversation_id}`, `POST /api/conversations/{conversation_id}/move` — Standalone (`scope=standalone`) and workspace (`scope=workspace&workspace_id=...`) conversations, history, and scope movement.
- `GET /api/documents`, `POST /api/documents/upload`, `DELETE /api/documents/{file_id}`, `POST /api/documents/reset` — Scoped document listing, multi-format upload, deletion, and reset (`workspace_id` or `conversation_id`).
- `GET /api/sources/preview`, `GET /api/sources/image` — Scope-validated source metadata, text previews, and binary PDF/image rendering.
- `POST /api/chat/ask` — Grounded RAG question answering with canonical conversation scope, `[C#]` citations, response-style preference, and sanitized diagnostics.

---

## L. Testing

**Backend (from repository root):**

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m pip check
```

**Frontend (from `frontend/`):**

```powershell
cd frontend
npm test
npm run lint
npm run build
```

---

## M. Limitations

- **Provider Quotas & Rate Limits:** Live LLM generation depends on external Gemini and Groq account quotas; when both primary and fallback providers fail or are rate-limited, the system returns a sanitized `generation_unavailable` response with retrieved source citations.
- **Grounded Abstention:** When the active Conversation Library or Workspace Library lacks sufficient supporting evidence, the assistant abstains (`insufficient_evidence`) instead of answering from general pretrained knowledge.
- **Single-Instance Persistence:** Local JSON manifests, ChromaDB, BM25S, and SQLite assume single-instance persistent storage without multi-tenant RBAC.
- **Synchronous Chat API:** `/api/chat/ask` returns a synchronous JSON response (no SSE token streaming).

---

## M. Render Free Docker Deployment (Configuration Only — Not Yet Deployed)

The repository includes a production multi-stage Docker configuration ([deployment/Dockerfile](deployment/Dockerfile) and [.dockerignore](.dockerignore)) that builds the React 19 SPA and serves it directly from FastAPI on a single web service.

### Render Service Settings
- **Repository:** Connect `https://github.com/Mohan-Nimmakayala/Multimodal-Knowledge-System` (`main` branch).
- **Runtime:** `Docker`
- **Dockerfile Path:** `deployment/Dockerfile`
- **Docker Build Context:** `.` (repository root)
- **Health Check Path:** `/api/health`
- **Port:** Automatically bound via `uvicorn backend.api.main:app --host 0.0.0.0 --port ${PORT:-10000}` (default `10000`).

### Runtime Profiles: Local Full ML vs Render Free Lightweight Demo

The application defaults to the full local ML profile unless explicitly configured via environment variables:

| Setting | Local Development (Default) | Render Free Lightweight Demo (Opt-In) |
|---|---|---|
| `DEPLOYMENT_PROFILE` | `local` | `render_free_demo` |
| `EMBEDDING_PROVIDER` | `local` (`all-MiniLM-L6-v2`, 384d) | `gemini` (`gemini-embedding-001`, 768d) |
| `RERANKER_ENABLED` | `true` (`cross-encoder/ms-marco-MiniLM-L6-v2`) | `false` (hybrid RRF only) |
| `PDF_TABLE_DETECTION_ENABLED` | `true` (`page.find_tables()` layout detection) | `false` (fast text/heading/list/code + OCR fallback) |
| `APP_PROFILE` | `local` (single persistent library) | `community_cloud` (per-browser isolated `sessions_v2/` cookie) |
| `APP_DATA_DIR` | `data` | `/tmp/mkis-data` (ephemeral demo storage) |

> **Vector Compatibility:** Local 384d MiniLM vectors and 768d Gemini vectors are **never mixed**. `VectorStore.ensure_embedding_compatible()` persists and validates `embedding_provider`, `embedding_model`, `embedding_dimensions`, and `embedding_config_version` per ChromaDB collection.

### Required & Recommended Environment Variables (Render Free Demo)
Set these at runtime in Render (**never** commit secrets or bake them into Docker build args):
- `DEPLOYMENT_PROFILE=render_free_demo`
- `APP_PROFILE=community_cloud`
- `APP_ENV=production`
- `APP_DATA_DIR=/tmp/mkis-data` (explicitly temporary demo storage)
- `SESSION_COOKIE_SECURE=true` (Render terminates HTTPS at the proxy)
- `SESSION_COOKIE_SAMESITE=lax`
- `EMBEDDING_PROVIDER=gemini`
- `GEMINI_EMBEDDING_MODEL=gemini-embedding-001`
- `GEMINI_EMBEDDING_DIMENSIONS=768`
- `RERANKER_ENABLED=false`
- `PDF_TABLE_DETECTION_ENABLED=false`
- `GEMINI_API_KEY` and `GEMINI_MODEL=gemini-3.5-flash-lite` (primary LLM + embedding provider; subject to current quota and model availability)
- `GROQ_API_KEY`, `GROQ_BASE_URL`, `GROQ_TEXT_MODEL`, `GROQ_VISION_MODEL` (secondary text-generation failover)
- `LLM_PRIMARY_PROVIDER=gemini`, `LLM_FALLBACK_PROVIDER=groq`, `LLM_FAILOVER_ENABLED=true`

> **Dependency Split:** The Docker image installs [`requirements-render.txt`](requirements-render.txt) (excluding PyTorch and Sentence-Transformers) for Render Free compatibility, while local development continues using [`requirements.txt`](requirements.txt) for the full ML stack.

### Temporary Storage, Resource Preflight & Honest Limitations
- **Ephemeral filesystem:** Render Free has **no persistent disk**. Uploaded documents, conversations, workspaces, ChromaDB vectors, BM25S indexes, and SQLite databases may be wiped on restarts, redeployments, or free-service spin-down.
- **Measured Docker Resource Preflight (`--memory=512m --cpus=0.1`):**
  - **Full local ML profile:** `389.8 MiB` idle, `465.1 MiB` after loading `all-MiniLM-L6-v2`, `503.3 MiB` + 120s PDF timeout, and `689.3 MiB` unconstrained with Cross-Encoder (**does not fit** Render Free).
  - **Lightweight demo profile (`render_free_demo`, `requirements-render.txt`):** `1.23 GB` image (down from `2.98 GB`), `95.6 MiB / 512 MiB (18.67%)` idle, startup in `22.5s`, `106.8 MiB / 512 MiB (20.86%)` peak after TXT (`2.35s`), 1-page PDF (`0.70s`), PNG OCR (`2.13s`), source previews, binary image response, and 1 hybrid RAG chat request (`1.39s`) with `TORCH_LOADED=False` and `ST_LOADED=False`.
- **Trade-offs & remaining caveats:**
  - Disabling `PDF_TABLE_DETECTION_ENABLED` skips `pymupdf-layout` table extraction (which otherwise saturates 0.1 vCPU and triggers 120s timeouts on PDFs).
  - Disabling `RERANKER_ENABLED` removes second-stage Cross-Encoder reranking on the public demo (hybrid RRF + evidence gate remain active).
  - `gemini-embedding-001` consumes Gemini API embedding quota and exhibits higher baseline cosine similarity for unrelated texts than MiniLM (the evidence gate still abstains properly on out-of-domain queries).
  - Free-tier spin-down causes ~27s cold starts on inactivity.

### First Deployment Verification Checklist
1. `GET /api/health` returns HTTP `200` with `"status": "ok"`, `"storage_ready": true`, and provider configured flags.
2. `GET /` loads the React app and `/assets/*` serves static bundles.
3. `GET /api/does-not-exist` returns JSON `404` (not `index.html`).
4. Upload a small TXT file, list it in the library, verify source preview, and send one chat query.
