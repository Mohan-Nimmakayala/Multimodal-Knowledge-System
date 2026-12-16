# Multimodal Knowledge Intelligence System

A local-first, chat-first AI knowledge assistant that ingests PDF, DOCX, TXT, PNG, and JPG/JPEG files, indexes their structure-aware text, OCR, and visual diagram content, and answers natural-language questions with verifiable source citations and original-document previews.

## Problem Statement

Searching across heterogeneous local documents, scanned pages, tables, and diagrams manually is slow and error-prone. Standard keyword search misses paraphrased concepts, while ungrounded LLMs fabricate facts. This system combines local semantic retrieval, lexical search, Knowledge Graph traversal, Cross-Encoder reranking, and strict citation verification so every claim is traceable to its source passage.

## Key Capabilities

- **Chat-First Assistant UI:** Modern dark-mode conversational interface (`frontend/app.py`) with lazy chat creation, persistent multi-turn history, cross-workspace chat switching, and integrated file attachments.
- **Multimodal Ingestion & OCR:** Structure-aware extraction for PDF (PyMuPDF), DOCX (`python-docx`), TXT/Markdown, and PNG/JPG/JPEG via Tesseract OCR plus local Qwen vision diagram analysis.
- **Hybrid, Graph & Agentic Retrieval:**
  - Dense semantic retrieval (`sentence-transformers/all-MiniLM-L6-v2` + ChromaDB)
  - Unicode-aware BM25S lexical search (`bm25s`)
  - Reciprocal Rank Fusion (RRF) + Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L6-v2`)
  - Provenance-aware SQLite Knowledge Graph & bounded Graph RAG (`APP_DATA_DIR/knowledge_graph/graph.db`)
  - Bounded Agentic RAG controller with strict tool allowlists and execution budgets
  - Multilingual cross-lingual retrieval (`intfloat/multilingual-e5-small`) across English, Hindi, Telugu, and Tamil
- **Grounded Answers & Source Previews:** Local Ollama/Qwen (`qwen3.5:4b`) generation with `[C#]` citation validation, insufficient-evidence abstention, retrieval-only fallback, and interactive PDF/DOCX/TXT/Image previews.
- **Workspaces, Collections & Versioning:** Scoped retrieval isolation, SHA-256 duplicate detection, immutable document versions, and local SQLite analytics/evaluation (`src/analytics/`).

## Directory Structure

```text
├── frontend/
│   └── app.py                     # Chat-first Streamlit UI entry point
├── backend/
│   ├── config.py                  # Centralized environment & APP_DATA_DIR configuration
│   ├── runtime_health.py          # Startup storage and inference health checks
│   └── src/
│       ├── ingestion/             # File validation, PDF/DOCX/TXT extraction, OCR & vision
│       ├── processing/            # Text cleaning and structure-aware chunking
│       ├── indexing/              # English & multilingual embeddings and ChromaDB stores
│       ├── retrieval/             # Dense, BM25S, hybrid RRF, query refiner, Cross-Encoder
│       ├── knowledge_graph/       # SQLite GraphStore, extractor, builder, Graph RAG
│       ├── agentic_rag/           # Bounded agent controller, tool registry, planner, assessor
│       ├── analytics/             # Local SQLite telemetry, metrics, and evaluation runner
│       ├── qa/                    # Grounded AnswerGenerator and Ollama client
│       └── services/              # Library, workspace, collection, version, preview, chat services
├── deployment/
│   ├── Dockerfile                 # Production container image (Python 3.12 + Tesseract)
│   └── deployment_readiness.md    # Architecture, backup/restore, and security guide
├── .streamlit/
│   └── config.toml                # 20 MB upload limit and dark theme
├── tests/                         # Pytest suite (154 automated tests)
├── docs/                          # Architecture, roadmap, and stage reports
├── .env.example                   # Safe environment variable template
├── .dockerignore                  # Excludes secrets, venv, and runtime data
└── requirements.txt               # Python dependencies
```

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit (`>=1.68.0`) |
| Backend | Python (`3.12`) |
| Extraction & OCR | PyMuPDF, `python-docx`, Pillow, Tesseract OCR (`eng`) |
| Embeddings & Reranking | `sentence-transformers/all-MiniLM-L6-v2`, `intfloat/multilingual-e5-small`, `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Vector & Lexical Search | ChromaDB (`PersistentClient`), `bm25s` |
| Graph & Analytics Storage | Embedded SQLite (`WAL` mode) |
| Local LLM / Vision | Ollama (`qwen3.5:4b`) or OpenAI-compatible endpoint |

## Environment Configuration

Copy `.env.example` to `.env` for local overrides (never commit `.env`):

- `APP_ENV`: `development` or `production`
- `APP_DATA_DIR`: Central persistent data root (default `data`, `/data` in Docker)
- `LLM_PROVIDER`: `ollama` (default), `openai_compatible`, or empty for retrieval-only mode
- `OLLAMA_BASE_URL` / `OLLAMA_MODEL` / `OLLAMA_ALLOW_REMOTE`: Ollama endpoint (`http://localhost:11434`, `qwen3.5:4b`)
- `MAX_FILE_SIZE_MB`: `20` (synchronized with `.streamlit/config.toml`)

## Local Setup & Launch

1. **Create and activate virtual environment (Python 3.12):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Install Tesseract OCR** (`eng` language data) and ensure `tesseract` is on `PATH` (or set `TESSERACT_CMD`).
3. **Start Ollama (optional, for local Qwen synthesis & vision):**
   ```powershell
   ollama serve
   ollama pull qwen3.5:4b
   ```
4. **Launch Streamlit from the repository root:**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run frontend/app.py
   ```

## Docker Build & Run

Build from the repository root using `deployment/Dockerfile`:

```bash
docker build -f deployment/Dockerfile -t mkis-app .
docker run -d -p 8501:8501 \
  -v mkis_data:/data \
  -e APP_DATA_DIR=/data \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  -e OLLAMA_ALLOW_REMOTE=true \
  mkis-app
```

## Testing

Run the full automated test suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Streamlit Community Cloud Deployment

For free hosted demo deployment on Streamlit Community Cloud using Google's Gemini API (`gemini-3.6-flash`) and `APP_PROFILE=community_cloud`:

- Entry point: `frontend/app.py`
- System packages: `packages.txt` (`tesseract-ocr`, `tesseract-ocr-eng`)
- Python dependencies: `requirements.txt`
- **Session-Isolated Uploads (Empty Start):** Hosted Community Cloud sessions start with an empty Knowledge Library (no automatic sample corpus ingestion). Visitors can attach multiple documents (`PDF`, `DOCX`, `TXT`, `PNG`, `JPG`, `JPEG`, up to `20 MB`) from the chat composer. Each browser session gets an isolated temporary ChromaDB collection, upload directory, manifest, and BM25S lexical index under `sessions_v2/<session_id>` (updating the namespace resets prior temporary session libraries).
- **Grounded Generation & Evidence Gate:** Hybrid retrieval results are screened by a lightweight evidence relevance gate (`backend/src/retrieval/evidence_gate.py`). Unrelated passages trigger `insufficient_evidence`; provider failures return `generation_unavailable` with sanitized error diagnostics and preserved source citations rather than dumping raw passages. Both Gemini and local Ollama/Qwen share grounded formatting and `[C#]` citation validation rules.
- **Local vs. Cloud Profile:** `APP_PROFILE=local` (default) uses persistent `data/` storage, local Ollama/Qwen, reranking, Knowledge Graph, Agentic RAG, and persistent conversations; `APP_PROFILE=community_cloud` uses Gemini API, temporary session-isolated storage, and resource-bounded retrieval.
- Configure `APP_PROFILE = "community_cloud"` and `GEMINI_API_KEY` in Streamlit Secrets (never commit keys to Git).
- Full guide: [`deployment/community_cloud.md`](deployment/community_cloud.md)

## Security & Deployment Scope

- **Target Scope:** Designed for **private, single-user deployment** behind an authenticated HTTPS reverse proxy or VPN with `APP_DATA_DIR` mounted on a persistent volume.
- **Multi-User Limitation:** Multi-user authentication and per-user storage isolation are **not** implemented. Do not expose this application publicly without an external access-control layer.
- **Cloud Status:** Containerization artifacts are prepared and verified locally; no cloud deployment has been performed yet.
