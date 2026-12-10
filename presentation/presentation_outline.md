# Project 5 Final Presentation Outline (10 Slides)

1. **Title & Overview:** Multimodal Knowledge Intelligence System — NxtWise AI/ML Internship Project 5.
2. **Problem Statement:** Scattered multi-format knowledge and limitations of manual search / keyword matching.
3. **Objectives & MVP Scope:** Supported formats (PDF, DOCX, TXT, PNG, JPG), local MVP scope vs. post-MVP exclusions.
4. **Technology Stack:** Python 3.12.10, Streamlit, PyMuPDF, python-docx, Tesseract OCR, Sentence-Transformers (`all-MiniLM-L6-v2`), ChromaDB, pytest.
5. **System Architecture:** Ingestion → Cleaning/Chunking → Embeddings/ChromaDB → Retrieval/Citations/Fallback workflow.
6. **Document Ingestion & OCR:** Content validation, page-level PDF metadata, DOCX/TXT extraction, Tesseract OCR (`eng`).
7. **Embeddings, Retrieval & Grounding:** `all-MiniLM-L6-v2` (384-dim), cosine similarity, `MIN_RELEVANCE_SCORE=0.19`, retrieval-only fallback & insufficient-evidence abstention.
8. **Streamlit Application Demo:** Document Upload, Knowledge Library (UUID4 + SHA-256 + delete/reset), Ask Questions with `[C#]` citations.
9. **Testing, Evaluation & Measured Results:** 58 passing pytest tests; 23-query synthetic evaluation (`n=15` answerable: Hit@5 `1.0000`, Precision@5 `0.6522`, Recall@5 `1.0000`, MRR `1.0000`; `0/5` unsupported false positives); CPU timings.
10. **Limitations, Future Work & Conclusion:** Retrieval-only default (no live LLM key), scanned PDF OCR excluded, single-user local scope, post-MVP roadmap.
