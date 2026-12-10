# Architecture Documentation — Multimodal Knowledge Intelligence System

**Status:** Stage 07 Finalized MVP (All 7 implementation stages implemented and verified.)

## 1. Project Objective

Build a local, single-user AI/ML knowledge assistant that enables users to upload a small collection of text-based documents (`PDF`, `DOCX`, `TXT`) and images containing readable printed text (`PNG`, `JPG`/`JPEG`), extract and index their contents into a local vector store, and ask natural-language questions that return concise answers grounded in retrieved evidence with traceable source references.

## 2. Defined MVP Scope

### In Scope (Required MVP)
- Local single-user Streamlit web application.
- Upload and validation for `PDF`, `DOCX`, `TXT`, `PNG`, and `JPG`/`JPEG` files.
- Text extraction from `PDF`, `DOCX`, and `TXT`, plus OCR for `PNG`/`JPG` images.
- Text cleaning, overlapping chunking, and metadata preservation.
- Local embeddings (`sentence-transformers/all-MiniLM-L6-v2`) and persistent vector storage (`ChromaDB`).
- Semantic retrieval and evidence-grounded question answering with source citations.
- Insufficient-evidence disclosure and retrieval-only fallback mode when no LLM credentials are configured.
- Basic knowledge library controls (list uploaded files, remove/reset collection).

### Out of Scope (Deferred Post-MVP)
- Multi-tenant SaaS, authentication/SSO, RBAC, or audit workflows.
- Audio/video transcription or understanding.
- Complex chart, diagram, scene, or handwriting understanding.
- Custom model training or fine-tuning.
- Distributed ingestion pipelines or separate backend/frontend frameworks (no FastAPI, React, LangChain, LangGraph, or FAISS).

## 3. Selected Technology Stack

| Component | Selected Technology | Stage 01 Status |
|---|---|---|
| Application interface | Streamlit | Implemented (`app.py` integrated with upload, library, and QA) |
| Programming language | Python (3.12.10) | Verified |
| PDF extraction | PyMuPDF (`pymupdf`) | Implemented (`src/ingestion/pdf_extractor.py`) |
| DOCX extraction | python-docx | Implemented (`src/ingestion/docx_extractor.py`) |
| TXT extraction | Python standard library | Implemented (`src/ingestion/txt_extractor.py`) |
| Image OCR | Tesseract OCR (`v5.4.0`) via `pytesseract` + `Pillow` | Implemented (`src/ingestion/image_ocr.py`) |
| Text processing | Python | Implemented (`src/processing/text_cleaner.py`, `src/processing/chunker.py`) |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`) | Implemented (`src/indexing/embedding_service.py`) |
| Vector database | ChromaDB (persistent local storage) | Implemented (`src/indexing/vector_store.py`) |
| Answer generation | Configurable LLM provider + retrieval-only fallback | Implemented (`src/qa/answer_generator.py`; retrieval-only fallback active when credentials unset) |
| Configuration | `python-dotenv` + `config.py` | Implemented |
| Testing | `pytest` | Installed in `.venv`; Stage 02 ingestion tests passing |

## 4. High-Level System Architecture

```mermaid
flowchart TD
    UI[Streamlit UI: app.py] --> Upload[Document Upload]
    UI --> Lib[Knowledge Library]
    UI --> QA[Ask Questions]
    Upload --> LibSvc[library_service.py]
    LibSvc --> Ing[ingestion_pipeline.py & file_validator.py]
    Ing --> Extract[PDF / DOCX / TXT / Image OCR]
    Extract --> Clean[text_cleaner.py & chunker.py]
    Clean --> Emb[embedding_service.py: all-MiniLM-L6-v2]
    Emb --> DB[(ChromaDB: data/vector_store/)]
    LibSvc --> Manifest[(data/library_manifest.json & data/uploads/)]
    QA --> QASvc[question_service.py]
    QASvc --> Emb
    QASvc --> Ret[retriever.py]
    DB --> Ret
    Ret --> Ans[answer_generator.py]
    Ans --> UI
```

### Simplified End-to-End Workflow (Presentation View)

```text
Upload (PDF/DOCX/TXT/PNG/JPG) ─► Validate & Extract/OCR ─► Clean & Chunk ─► Embed (MiniLM) ─► ChromaDB
                                                                                                  │
Question ─► Embed Query ─► Cosine Retrieval ─► Citations + (Grounded LLM or Retrieval-Only Fallback) ◄─┘
```

## 5. Document Ingestion Workflow *(Implemented — Stage 02)*

1. Uploaded file bytes and filename enter `src/ingestion/ingestion_pipeline.py` (`ingest_file`).
2. `src/ingestion/file_validator.py` validates filename, case-insensitive extension against `Config.SUPPORTED_EXTENSIONS`, non-empty payload, size limit (`Config.MAX_FILE_SIZE_MB`), and actual file signature/format (rejecting mismatches and corrupt files).
3. Validated files are routed by type:
   - `PDF` (`pdf_extractor.py`): Page-by-page selectable text extraction via `pymupdf`, retaining 1-based `page_number` per unit and warning on blank/image-only pages.
   - `DOCX` (`docx_extractor.py`): Non-empty paragraph extraction via `python-docx`.
   - `TXT` (`txt_extractor.py`): Text decoding via `utf-8-sig`, `cp1252`, and `latin-1` fallbacks.
   - `PNG`/`JPG`/`JPEG` (`image_ocr.py`): Image mode normalization (`RGB`/`L`) via `Pillow` and English OCR (`Config.OCR_LANGUAGE`) via `pytesseract`, resolving Tesseract via `Config.TESSERACT_CMD`, `PATH`, or standard install folders.
4. All extractors return a uniform dictionary contract: `success`, `file_name`, `file_type`, `extracted_text`, `content_units` (list of `{"text", "metadata"}`), `metadata`, `warnings`, and `error`.

## 6. Text-Processing and Chunking Workflow *(Implemented — Stage 03)*

1. `src/processing/text_cleaner.py` (`clean_text`) normalizes Unicode (`NFKC`), removes safe extraction artifacts (null bytes, BOM, zero-width spaces), normalizes newlines, collapses horizontal whitespace, and preserves paragraph boundaries, case, punctuation, numbers, dates, and identifiers.
2. `src/processing/chunker.py` (`chunk_content_units`) processes each Stage 02 content unit independently (never merging across PDF pages or separate documents) and splits along paragraph and sentence boundaries with tokenizer-aware fallback.
3. Default implementation targets are `CHUNK_SIZE=180` tokens and `CHUNK_OVERLAP=30` tokens, bounded by the loaded model's `max_seq_length` minus special-token safety margin.
4. Every chunk retains ChromaDB-compatible scalar metadata: `chunk_id`, `file_id`, `file_name`, `file_type`, `source_type`, `unit_index`, `chunk_index`, plus `page_number` (PDF only) or `image_name` (PNG/JPG only).

## 7. Embedding and Vector-Indexing Workflow *(Implemented — Stage 03)*

1. `src/indexing/embedding_service.py` (`EmbeddingService`) loads `sentence-transformers/all-MiniLM-L6-v2` once per `(model_name, device)` cache key, selects CPU or CUDA automatically, generates batched embeddings, and validates finite values and vector dimensions.
2. `src/indexing/vector_store.py` (`VectorStore`) persists chunks, embeddings, and metadata in a local `ChromaDB` `PersistentClient` at `data/vector_store/` using cosine distance (`hnsw:space: cosine`).
3. `src/services/knowledge_service.py` (`index_file`) orchestrates `ingest_file()` → `chunk_content_units()` → `embed_texts()` → `upsert_chunks()` using an explicitly supplied unique `file_id` (UUID-based for uploaded files) or deterministic `build_file_id()` for direct fixture indexing.
4. `src/services/library_service.py` manages safe upload storage under `data/uploads/` (`{file_id}_{safe_filename}`), SHA-256 duplicate-content detection, atomic JSON manifest persistence (`data/library_manifest.json`), merged ChromaDB + manifest library listing (preserving pre-existing sample vectors), individual removal by `file_id`, and safe collection reset.

## 8. Retrieval and Question-Answering Workflow *(Implemented — Stage 04)*

1. `src/retrieval/retriever.py` (`retrieve_relevant_chunks`) validates the question, embeds it with `EmbeddingService`, queries `VectorStore` (`knowledge_base`, top-`RETRIEVAL_TOP_K`, default `5`), converts ChromaDB cosine distance to similarity (`max(0.0, min(1.0, 1.0 - distance))`), and filters out chunks below `MIN_RELEVANCE_SCORE` (`0.19`, calibrated in Stage 06).
2. `src/services/question_service.py` (`answer_question`) passes retrieved chunks to `src/qa/answer_generator.py` (`AnswerGenerator`).
3. If an OpenAI-compatible LLM provider, API key, and model are configured, `AnswerGenerator` sends a grounded prompt (treating `<evidence>` as untrusted data) and validates returned `[C#]` citation markers against retrieved chunks.
4. Otherwise, `AnswerGenerator` returns the DPR-required `retrieval_fallback` response without making external API calls.

## 9. Source Metadata and Citation Strategy *(Implemented — Stage 04)*

- `build_citations` in `src/retrieval/retriever.py` constructs deduplicated citations (`C1`, `C2`, ...) from actual retrieved chunk metadata (`file_name`, `file_type`, `page_number` for PDFs, `image_name` for images) while preserving `chunk_ids` links.
- PDFs format as `<filename> — Page <N>`; DOCX, TXT, and images format as `<filename>` without inventing page numbers.

## 10. Insufficient-Evidence and Retrieval-Only Fallback Strategy *(Implemented — Stage 04)*

- **Relevance vs. sufficiency:** Passing `MIN_RELEVANCE_SCORE` (`0.19`) indicates topical relevance, not proof of a complete answer. When an LLM is configured, it is instructed to abstain (`INSUFFICIENT_EVIDENCE`) if the evidence does not answer the full question.
- **Insufficient evidence:** When no chunks pass `MIN_RELEVANCE_SCORE` (or the LLM abstains), `answer_mode` is set to `insufficient_evidence` with `evidence_sufficient=False`.
- **Retrieval-only fallback:** When no LLM credentials are configured, `answer_mode` is set to `retrieval_fallback` (`evidence_sufficient=None`), returning retrieved passages and citations while explicitly stating that no AI answer or complete sufficiency check was performed.

## 11. Planned Modular Directory Organization

```text
├── app.py                     # Streamlit UI entry point (Stage 01 shell implemented)
├── config.py                  # Centralized configuration via python-dotenv (Implemented)
├── requirements.txt           # Project dependencies across stages (Created)
├── .env.example               # Environment variable template (Created)
├── .gitignore                 # Exclusions for secrets, venv, cache, and generated data
├── src/
│   ├── ingestion/             # File validation, PDF/DOCX/TXT extraction, image OCR (Stage 02)
│   ├── processing/            # Text cleaning and overlapping chunking (Stage 03)
│   ├── indexing/              # Embeddings and ChromaDB persistence (Stage 03)
│   ├── retrieval/             # Similarity search and relevance filtering (Stage 04)
│   ├── qa/                    # Grounded LLM synthesis and retrieval-only fallback (Stage 04)
│   └── services/              # End-to-end orchestration for Streamlit UI (Stage 05)
├── data/
│   ├── uploads/               # Runtime uploaded files (git-ignored)
│   └── vector_store/          # Persistent ChromaDB storage (git-ignored)
├── sample_data/               # Non-confidential test fixtures and preparation plan
├── tests/                     # Pytest suite (Stage 06)
└── docs/
    ├── architecture.md        # System architecture and design decisions
    └── implementation_plan.md # Seven-day execution plan and status
```
