# Known Limitations & Future Enhancements — Multimodal Knowledge Intelligence System

## Current MVP Limitations

1. **Single-user local deployment:** Designed for local, single-user execution via Streamlit; does not support concurrent multi-user sessions or cloud-scale storage.
2. **No enterprise authentication or access control:** No user login, SSO, RBAC, or audit logging.
3. **No audio or video processing:** Audio transcription and video summarization are out of scope for the one-week MVP.
4. **No handwriting or complex chart understanding:** Image OCR supports clear printed English text, and local Ollama vision (`qwen3.5:4b`) extracts structured workflows/components from diagrams and infographics; handwriting, dense numerical plots, and audio/video remain out of scope.
5. **No OCR or vision on scanned PDFs:** PDF extraction reads selectable text via PyMuPDF; image-only/scanned PDF pages emit a warning rather than running page-level OCR or vision.
6. **CPU/local hardware execution in verified environment:** Embeddings (`all-MiniLM-L6-v2`) run on CPU (`~3.0s` initial model load). Local Qwen inference (`qwen3.5:4b`) takes `~11–25s` for text synthesis and `~109.6s` for dense multi-column diagram vision analysis (with in-memory `1600px` max-dimension downscaling and `num_ctx=16384`).
7. **Small synthetic evaluation set:** Retrieval metrics (`Hit@5=1.0`, `MRR=1.0`) were measured on a 23-query synthetic dataset over 5 sample files and do not establish production-scale retrieval accuracy.
8. **Local Ollama dependency & retrieval-only fallback:** Answer synthesis depends on a running local Ollama server with an installed Qwen model (or optional OpenAI-compatible credentials). When Ollama is unavailable or unconfigured, the system automatically falls back to retrieval-only mode.
9. **Single-turn Q&A only:** No multi-turn conversational memory across questions.

## Proposed Future Enhancements (Post-MVP)

- Page-level OCR fallback for scanned/image-only PDFs.
- Audio/video transcription with timestamped retrieval.
- Vision-language support for charts, tables, and diagrams.
- Multi-user workspaces, authentication, and evaluation/monitoring dashboards.
