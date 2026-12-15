# Phase 3 — Deployment Readiness, Security & Operations Guide

## 1. Provider-Neutral Deployment Architecture

```text
  [ User Browser ]
         │  HTTPS (Reverse Proxy / Auth Gate for private single-user access)
         ▼
  [ Streamlit Container (:8501) ]
    ├── app.py + src/services/ (Ingestion, Retrieval, Graph, Agentic, Analytics)
    ├── System Binary: tesseract-ocr (eng)
    ├── HF Model Cache (/home/appuser/.cache/huggingface or mounted volume)
    └── Persistent Volume (APP_DATA_DIR=/data)
          ├── uploads/, document_versions/, visual_analysis/
          ├── vector_store/ (ChromaDB), lexical_index/ (BM25S)
          ├── knowledge_graph/graph.db, analytics/analytics.db
          ├── conversations/ (index.json + conv_*.json)
          └── library_manifest.json, workspace_manifest.json
         │
         ▼  HTTP /api/chat (OLLAMA_ALLOW_REMOTE=true) or OpenAI-compatible HTTPS
  [ Separate Inference Service (Ollama + qwen3.5:4b or OpenAI-compatible API) ]
```

## 2. Persistent Storage & Environment Variables

All persistent storage resolves from `APP_DATA_DIR` (default `./data` in local dev, `/data` in Docker). Key variables:
- `APP_ENV` (`development` | `production`), `LOG_LEVEL` (`INFO` | `WARNING` | `ERROR`)
- `APP_DATA_DIR` (central persistent root)
- `LLM_PROVIDER` (`ollama`, `openai_compatible`, or empty for retrieval-only fallback)
- `OLLAMA_BASE_URL`, `OLLAMA_MODEL` (`qwen3.5:4b`), `OLLAMA_ALLOW_REMOTE` (`true` when Ollama runs in a separate container/host)
- `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL` (sensitive credentials; never committed)

## 3. Model Requirements & Caching

- `sentence-transformers/all-MiniLM-L6-v2` (~90 MB, 384-dim English dense)
- `intfloat/multilingual-e5-small` (~470 MB, 384-dim multilingual dense)
- `cross-encoder/ms-marco-MiniLM-L6-v2` (~90 MB, reranker)
- `qwen3.5:4b` (~3.4 GB in Ollama, hosted in the inference service)

Pre-bake or mount the Hugging Face cache volume so container restarts do not re-download models.

## 4. Single-User vs. Multi-User Security Assessment

- **Private Single-User (Recommended Initial Target):** Place behind an HTTPS reverse proxy with basic/SSO authentication or VPN/Tailscale; mount `APP_DATA_DIR` on a persistent volume; keep `data/` unexposed to static serving.
- **Multi-User Gap Assessment:** Although Streamlit supports multiple browser tabs, the current storage (`data/conversations/`, `library_manifest.json`, `workspace_manifest.json`, `graph.db`, `analytics.db`) is shared. Multi-user SaaS would require user authentication, mandatory `owner_user_id` scoping on every manifest/ChromaDB/BM25/SQLite query, and authorization checks before preview/delete/restore.

## 5. Backup & Restoration Procedures

- **Backup:** Stop writes (or snapshot volume), copy the entire `APP_DATA_DIR` directory (including `uploads/`, `document_versions/`, `vector_store/`, `lexical_index/`, `knowledge_graph/graph.db`, `analytics/analytics.db`, `conversations/`, and `*.json` manifests) to encrypted off-host storage. For live SQLite DBs, use `sqlite3 <db> ".backup '<dest>'"`.
- **Restore:** Stop the application container, restore the `APP_DATA_DIR` snapshot to the persistent volume with matching permissions (`appuser`), start the container, and verify `/_stcore/health` and `run_startup_checks()`.
