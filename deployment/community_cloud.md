# Streamlit Community Cloud Deployment Guide

This guide describes how to deploy the **Multimodal Knowledge Intelligence System** to **Streamlit Community Cloud** using the `community_cloud` runtime profile and Google's Gemini API (`gemini-3.6-flash`).

## Architecture Overview (`APP_PROFILE=community_cloud`)

- **LLM Provider:** `openai_compatible` using Gemini's OpenAI-compatible endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`) and `gemini-3.6-flash` (with `temperature` omitted for `gemini-3.6-flash`).
- **Embeddings & Retrieval:** Local `sentence-transformers/all-MiniLM-L6-v2` on CPU (`EMBEDDING_BATCH_SIZE=8`), ChromaDB dense retrieval, and BM25S lexical retrieval combined via Reciprocal Rank Fusion (RRF).
- **OCR:** System Tesseract OCR (`tesseract-ocr` and `tesseract-ocr-eng`) installed via root `packages.txt`.
- **Storage, Attachments & Session Isolation:** Uses an ephemeral temporary directory (`mkis-community-cloud-data/sessions/<session_id>` under the OS temp folder) per browser session. On startup, each session seeds the bundled `sample_data/` corpus (`sample_policy.pdf`, `sample_guide.docx`, `sample_notes.txt`, `sample_notice.png`, `sample_notice.jpg`) into its own isolated ChromaDB collection, upload directory, library manifest, and BM25S lexical index. Visitors can attach multiple files (`PDF`, `DOCX`, `TXT`, `PNG`, `JPG`, `JPEG`, up to `MAX_FILE_SIZE_MB`, default `20 MB`) directly in the chat composer; uploads are indexed into that session's isolated storage only, never exposed to other sessions, and bundled sample documents remain protected against deletion or reset. Chat history is session-only.
- **Resource-Bounded Cloud Defaults:** Cross-Encoder reranking, query refinement, multilingual retrieval, Knowledge Graph extraction/retrieval, Agentic RAG, analytics DB writes, and local Ollama vision are disabled in `community_cloud` mode so the app fits comfortably within Community Cloud free-tier memory limits. Local execution (`APP_PROFILE=local`) preserves all capabilities unchanged.

## Deployment Steps

1. **Repository & Entry Point**
   - Repository: `https://github.com/Mohan-Nimmakayala/Multimodal-Knowledge-System`
   - Branch: `main`
   - Main file path: `frontend/app.py`
   - System packages: `packages.txt` at the repository root (`tesseract-ocr`, `tesseract-ocr-eng`)
   - Python dependencies: `requirements.txt` at the repository root

2. **Configure Streamlit Secrets**
   In the Streamlit Community Cloud app dashboard (**Settings → Secrets**), paste the following TOML template and replace the placeholder with your actual Gemini API key (never commit secrets to Git):

   ```toml
   APP_PROFILE = "community_cloud"
   GEMINI_API_KEY = "YOUR_GEMINI_API_KEY_HERE"
   GEMINI_MODEL = "gemini-3.6-flash"
   ```

3. **Deploy & Verify**
   - Deploy from `main` with `frontend/app.py`.
   - Confirm the app boots, seeds the 5 sample documents from `sample_data/`, and answers questions with source citations and previews.
   - If `GEMINI_API_KEY` is omitted or invalid, the app safely falls back to **retrieval-only mode** with source citations and never exposes credentials in UI warnings or logs.
