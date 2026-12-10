# Known Limitations & Future Enhancements — Multimodal Knowledge Intelligence System

## Current MVP Limitations

1. **Single-user local deployment:** Designed for local, single-user execution via Streamlit; does not support concurrent multi-user sessions or cloud-scale storage.
2. **No enterprise authentication or access control:** No user login, SSO, RBAC, or audit logging.
3. **No audio or video processing:** Audio transcription and video summarization are out of scope for the one-week MVP.
4. **No handwriting or complex visual understanding:** Image OCR supports clear, printed English text in uploaded `PNG`/`JPG` files; handwriting, charts, diagrams, and scene understanding are not supported.
5. **No OCR on scanned PDFs:** PDF extraction reads selectable text via PyMuPDF; image-only/scanned PDF pages emit a warning rather than running page-level OCR.
6. **CPU-only local execution in verified environment:** Embeddings (`all-MiniLM-L6-v2`) run on CPU (`~3.0s` initial model load, `<0.6s` to index the 5-file sample collection).
7. **Small synthetic evaluation set:** Retrieval metrics (`Hit@5=1.0`, `MRR=1.0`) were measured on a 23-query synthetic dataset over 5 sample files and do not establish production-scale retrieval accuracy.
8. **Retrieval-only fallback as demonstrated default:** No live external LLM API credentials are configured in the repository, so answers are returned in retrieval-only fallback mode unless the user supplies `LLM_PROVIDER`, `LLM_API_KEY`, and `LLM_MODEL`.
9. **Single-turn Q&A only:** No multi-turn conversational memory across questions.

## Proposed Future Enhancements (Post-MVP)

- Page-level OCR fallback for scanned/image-only PDFs.
- Audio/video transcription with timestamped retrieval.
- Vision-language support for charts, tables, and diagrams.
- Multi-user workspaces, authentication, and evaluation/monitoring dashboards.
