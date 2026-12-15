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
| Image understanding | Tesseract OCR (`v5.4.0`) + Ollama local vision (`qwen3.5:4b`) | Implemented (`src/ingestion/image_ocr.py`, `src/ingestion/image_understanding.py`) |
| Text processing | Python | Implemented (`src/processing/text_cleaner.py`, `src/processing/chunker.py`) |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`) | Implemented (`src/indexing/embedding_service.py`) |
| Vector database | ChromaDB (persistent local storage) | Implemented (`src/indexing/vector_store.py`) |
| Answer generation | Configurable LLM provider (local Ollama `qwen3.5:4b` default, OpenAI-compatible, or retrieval-only fallback) | Implemented (`src/qa/ollama_client.py`, `src/qa/answer_generator.py`) |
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

## 5. Document Ingestion Workflow *(Implemented — Stage 02 / 09 / 12)*

1. Uploaded file bytes and filename enter `src/ingestion/ingestion_pipeline.py` (`ingest_file`).
2. `src/ingestion/file_validator.py` validates filename, case-insensitive extension against `Config.SUPPORTED_EXTENSIONS`, non-empty payload, size limit (`Config.MAX_FILE_SIZE_MB`), and actual file signature/format (rejecting mismatches and corrupt files).
3. Validated files are routed by type and emit Stage 12 `structured_blocks` (`src/ingestion/document_structure.py`, `structure_version="stage12_v1"`):
   - `PDF` (`pdf_extractor.py`): Page-by-page extraction via PyMuPDF (`get_text("dict")` + `find_tables()`), preserving 1-based `page_number`, reading order (two-column vs. natural), headings/lists/code/tables, and falling back to `extract_image_text()` OCR (`pdf_ocr_fallback`) on pages lacking native text.
   - `DOCX` (`docx_extractor.py`): Interleaved body-order extraction (`CT_P` + `CT_Tbl`), preserving `Heading 1..6` hierarchy, list styles, and native tables without inventing page numbers.
   - `TXT` (`txt_extractor.py`): Text decoding via `utf-8-sig`, `cp1252`, and `latin-1` fallbacks plus explicit Markdown heading, fenced code, Markdown table, list, and paragraph parsing.
   - `PNG`/`JPG`/`JPEG` (`image_ocr.py` + `image_understanding.py`): Runs Tesseract OCR (`image_ocr`) and local Ollama vision (`image_visual_analysis`, `qwen3.5:4b`) independently, converting structured diagram JSON (`regions`, `nodes`, `connections`, `flows`, `uncertainties`) into searchable directional prose via `visual_analysis_to_text()`. If vision is unavailable, OCR-only indexing continues with a warning.
4. All extractors return a uniform dictionary contract: `success`, `file_name`, `file_type`, `extracted_text`, `content_units` (list of `{"text", "metadata"}`), `metadata`, `warnings`, and `error`.

## 6. Text-Processing and Chunking Workflow *(Implemented — Stage 03 / 12)*

1. `src/processing/text_cleaner.py` (`clean_text`) normalizes Unicode (`NFKC`), removes safe extraction artifacts (null bytes, BOM, zero-width spaces), normalizes newlines, collapses horizontal whitespace (or preserves indentation for code blocks), and preserves paragraph boundaries, case, punctuation, numbers, dates, and identifiers.
2. `src/processing/chunker.py` (`chunk_content_units`) processes each content unit independently (never merging across PDF pages or separate documents). When `structured_blocks` are present, it groups prose within the same `section_path`, prepends concise `[Section: ...]` context, splits large tables deterministically at row boundaries with repeated `Columns:` headers, and splits large code blocks at line boundaries.
3. Default implementation targets are `CHUNK_SIZE=180` tokens and `CHUNK_OVERLAP=30` tokens, bounded by the loaded model's `max_seq_length` minus special-token safety margin.
4. Every chunk retains ChromaDB-compatible scalar metadata: `chunk_id`, `file_id`, `file_name`, `file_type`, `source_type`, `unit_index`, `chunk_index`, plus `page_number` (PDF only), `image_name` (PNG/JPG only), and applicable Stage 12 fields (`content_type`, `section_path`, `block_index`, `table_index`, `row_start`, `row_end`, `citation_location`, `structure_version`).

## 7. Embedding and Vector-Indexing Workflow *(Implemented — Stage 03)*

1. `src/indexing/embedding_service.py` (`EmbeddingService`) loads `sentence-transformers/all-MiniLM-L6-v2` once per `(model_name, device)` cache key, selects CPU or CUDA automatically, generates batched embeddings, and validates finite values and vector dimensions.
2. `src/indexing/vector_store.py` (`VectorStore`) persists chunks, embeddings, and metadata in a local `ChromaDB` `PersistentClient` at `data/vector_store/` using cosine distance (`hnsw:space: cosine`).
3. `src/services/knowledge_service.py` (`index_file`) orchestrates `ingest_file()` → `chunk_content_units()` → `embed_texts()` → `upsert_chunks()` using an explicitly supplied unique `file_id` (UUID-based for uploaded files) or deterministic `build_file_id()` for direct fixture indexing.
4. `src/services/library_service.py`, `src/services/workspace_service.py`, `src/services/collection_service.py`, `src/services/document_version_service.py`, `src/services/sync_service.py`, and `src/services/document_classification_service.py` manage safe upload storage under `data/uploads/` and immutable versioned storage under `data/document_versions/`, collection-scoped SHA-256 duplicate-content detection, atomic JSON manifest persistence (`data/library_manifest.json` and `data/workspace_manifest.json`), structured visual-analysis JSON sidecars (`data/visual_analysis/{file_id}.json`), workspace/collection/version ownership (`workspace_id`, `collection_id`, `version_id`, `is_current_version`), incremental dry-run/apply sync, local Ollama classification suggestions with human review, in-place `move_document()`, `reprocess_document()`, idempotent legacy/version migration, individual removal by `file_id`, and collection reset (preserving workspace definitions).

## 8. Retrieval and Question-Answering Workflow *(Implemented — Stage 04 / 08 / 10 / 11)*

1. `src/retrieval/query_refiner.py` (`classify_query`, `refine_query`) classifies incoming questions (`direct`, `exact_identifier`, `conceptual`, `multi_part`, `comparison`). Simple `direct` and `exact_identifier` queries take a zero-latency heuristic skip; complex queries use local Ollama (`qwen3.5:4b`, `think: false`, JSON schema) to generate up to 2 focused sub-queries while always preserving the original question and all technical identifiers (capped at `MAX_RETRIEVAL_QUERIES=3`).
2. `src/retrieval/retriever.py` (`retrieve_relevant_chunks`) validates the query, embeds it with `EmbeddingService`, queries `VectorStore` (`knowledge_base`, top-`DENSE_CANDIDATE_K`, default `20`), converts ChromaDB cosine distance to similarity (`max(0.0, min(1.0, 1.0 - distance))`), and filters out chunks below `MIN_RELEVANCE_SCORE` (`0.19`).
3. `src/retrieval/lexical_retriever.py` (`LexicalIndex`, `retrieve_bm25_chunks`) maintains a persistent local `bm25s` index under `data/lexical_index/` synchronized via a SHA-256 corpus fingerprint over all ChromaDB chunks (PDF, DOCX, TXT, `image_ocr`, and `image_visual_analysis`), using technical-identifier-preserving tokenization (`tokenize_for_bm25`).
4. `src/retrieval/hybrid_retriever.py` (`retrieve_hybrid_chunks`, `multi_query_reciprocal_rank_fusion`) supports `dense`, `bm25`, and `hybrid` (default) modes, fusing dense and BM25 candidates across all retrieval queries via RRF (`RRF_K=60`) into a candidate pool of up to `RERANK_CANDIDATE_K` (`20`) deduplicated chunks.
5. `src/retrieval/reranker.py` (`CrossEncoderReranker`, `cross-encoder/ms-marco-MiniLM-L6-v2`) lazily loads and caches the local CrossEncoder, scores `(original_question, chunk_content)` pairs, applies deterministic tie-breaking and exact-identifier protection, and selects the top `RERANK_FINAL_TOP_K` (`5`) chunks. If the reranker fails to load or infer, the pipeline safely falls back to Stage 10 RRF ordering.
6. `src/services/question_service.py` (`answer_question`) optionally contextualizes follow-up questions via `src/services/conversation_context.py` (`contextualize_follow_up`, `build_bounded_context`), runs scoped retrieval with `contextualized_query`, and passes the **original** user question, bounded conversation context, `answer_style_preference`, and final top-k chunks to `src/qa/answer_generator.py` (`AnswerGenerator`). Conversations and per-message citation snapshots persist under `data/conversations/` via `src/services/conversation_service.py`.
7. If `LLM_PROVIDER=ollama` (default), `AnswerGenerator` calls the local Ollama `/api/chat` endpoint (`src/qa/ollama_client.py`) with `stream: false`, `think: false`, JSON Schema `format` enforcement, and `QWEN_SYSTEM_PROMPT` (treating `<evidence>` as untrusted data and formatting answers by question intent). OpenAI-compatible endpoints remain supported.
8. Post-generation validation checks both inline `[C#]` markers and `citation_ids` against retrieved citations; any invalid/missing citation, timeout, or server error safely triggers `retrieval_fallback` without fabricating answers.
9. Note: **Retrieval** (finding and reranking top-k candidate chunks) is strictly separate from **Generation** (synthesizing a grounded answer from those chunks).

## 9. Source Metadata, Citations, and Preview *(Implemented — Stage 04 / 12 / 13)*

- `build_citations` in `src/retrieval/retriever.py` constructs deduplicated citations (`C1`, `C2`, ...) keyed by `(file_id, file_name, file_type, page_number, image_name)` while preserving `chunk_ids` and Stage 12/13 location metadata (`block_index`, `section_path`, `table_index`, `row_start`, `row_end`, `citation_location`).
- PDFs format as `<filename> — Page <N>`; DOCX, TXT, and images format as `<filename>` without inventing page numbers.
- `src/services/source_preview_service.py` resolves `file_id` strictly via `data/library_manifest.json` inside `Config.UPLOAD_DIR` and powers the interactive **Source Preview & Navigation** panel in `app.py` (PyMuPDF page rendering/navigation/non-destructive bbox highlighting, DOCX section/table preview, raw TXT/code preview, and original image + provenance-separated OCR/vision preview).

## 10. Insufficient-Evidence and Retrieval-Only Fallback Strategy *(Implemented — Stage 04)*

- **Relevance vs. sufficiency:** Passing `MIN_RELEVANCE_SCORE` (`0.19`) indicates topical relevance, not proof of a complete answer. When an LLM is configured, it is instructed to abstain (`INSUFFICIENT_EVIDENCE`) if the evidence does not answer the full question.
- **Insufficient evidence:** When no chunks pass `MIN_RELEVANCE_SCORE` (or the LLM abstains), `answer_mode` is set to `insufficient_evidence` with `evidence_sufficient=False`.
- **Retrieval-only fallback:** When no LLM credentials are configured, `answer_mode` is set to `retrieval_fallback` (`evidence_sufficient=None`), returning retrieved passages and citations while explicitly stating that no AI answer or complete sufficiency check was performed.

## 10a. Knowledge Graph Extraction & Provenance Store *(Implemented — Stage 17)*

- `src/knowledge_graph/graph_store.py` (`GraphStore`) persists a local SQLite database at `data/knowledge_graph/graph.db` (`PRAGMA foreign_keys = ON`, WAL journal mode, schema migrations via `graph_schema_migrations`) containing `graph_entities`, `graph_entity_aliases`, `graph_facts`, `graph_fact_evidence`, `graph_entity_mentions`, and `graph_extraction_runs`.
- `src/knowledge_graph/entity_resolver.py` normalizes entity names, types, and predicates deterministically while preserving technical identifier punctuation (`java.util.Map`, `getOrDefault`, `ConcurrentModificationException`, `C++`, `.NET`, `Qwen3.5`) and separating entities by `(normalized_name, normalized_type)`.
- `src/knowledge_graph/graph_extractor.py` (`extract_chunk_graph`) invokes local Ollama (`qwen3.5:4b`, `think: false`, JSON Schema `format` enforcement) with untrusted `<chunk>` data isolation and strictly validates that every accepted relationship has a verbatim `evidence` substring present in the chunk text (normalized whitespace fallback allowed).
- `src/knowledge_graph/graph_builder.py` (`inspect_graph_build`, `build_graph_batch`) incrementally indexes eligible current-version ChromaDB chunks (`is_current_version != False`), records extraction run status (`succeeded`, `failed`, `empty`), supports bounded batches and failed-chunk retries, and synchronizes version/move/delete/reset lifecycle events via guarded hooks in `document_version_service.py`, `collection_service.py`, and `library_service.py`.

## 10b. Graph RAG Retrieval & Multi-Hop Reasoning *(Implemented — Stage 18)*

- `src/knowledge_graph/graph_query_planner.py` (`plan_graph_query`, `match_scoped_entities`) performs deterministic-first scoped entity/alias/predicate matching and optional local Ollama (`qwen3.5:4b`) query planning while preserving `original_user_question` and technical identifiers.
- `src/knowledge_graph/graph_retriever.py` (`retrieve_graph_chunks`) executes bounded, cycle-safe iterative traversal (`GRAPH_MAX_HOPS=2`) over current-version `evidence_validated` edges in the active `(workspace_id, collection_id)` scope and resolves every `source_chunk_id` against authoritative `VectorStore` (`ChromaDB`) records.
- `src/retrieval/hybrid_retriever.py` (`retrieve_hybrid_chunks`, `multi_query_reciprocal_rank_fusion`) integrates `graph` and `hybrid_graph` modes with Cross-Encoder reranking, and `src/qa/answer_generator.py` + `src/services/question_service.py` + `src/services/conversation_service.py` supply direction-preserving `Graph Relationship Context` and persist per-turn `graph_paths` and `graph_diagnostics`.

## 10c. Bounded Agentic RAG Orchestration *(Implemented — Stage 19)*

- `src/agentic_rag/tool_registry.py` (`InternalToolRegistry`, `APPROVED_TOOLS`) exposes 7 allowlisted retrieval/reranking operations with strict argument validation and server-injected `(workspace_id, collection_id, metadata_filters)` scope.
- `src/agentic_rag/retrieval_planner.py` (`create_retrieval_plan`) and `src/agentic_rag/evidence_assessor.py` (`assess_evidence_sufficiency`) select strategies deterministically first (with optional local Qwen planning/assessment) based on query intent and scoped graph coverage.
- `src/agentic_rag/agent_controller.py` (`run_agentic_rag`) executes the bounded state machine (`RECEIVE -> CONTEXTUALIZE -> PLAN -> RETRIEVE -> ASSESS -> RETRIEVE_AGAIN -> FUSE -> RERANK -> ANSWER -> PERSIST`) within `AGENT_MAX_RETRIEVAL_ROUNDS=2`, `AGENT_MAX_TOOL_CALLS=4`, `AGENT_MAX_TOTAL_CANDIDATES=40`, and `AGENT_TOTAL_EXECUTION_TIMEOUT_SECONDS=60`, persisting concise `agent_diagnostics` per conversation turn and falling back safely to conventional Hybrid RAG on controller failure.

## 10d. Evaluation Dashboard & Multilingual Retrieval *(Implemented — Stage 20)*

- `src/analytics/` (`analytics_store.py`, `telemetry_service.py`, `evaluation_service.py`, `metrics.py`) persists privacy-conscious operational telemetry and reproducible historical evaluation runs in `data/analytics/analytics.db`, powering the `Analytics & Evaluation` tab in `app.py`.
- `src/indexing/multilingual_embedding_service.py` (`intfloat/multilingual-e5-small` with E5 `query:`/`passage:` prefixes) and `src/indexing/multilingual_vector_store.py` (`knowledge_base_multilingual`) provide a separate, incrementally synchronized multilingual vector index that resolves candidates against the authoritative `knowledge_base` collection, paired with Unicode-aware BM25S (`lexical_retriever.py`), conservative language detection (`language_service.py`), and OCR language-pack validation (`image_ocr.py`).

## 11. Planned Modular Directory Organization

```text
├── app.py                     # Streamlit UI entry point
├── config.py                  # Centralized configuration via python-dotenv
├── requirements.txt           # Project dependencies across stages
├── .env.example               # Environment variable template
├── .gitignore                 # Exclusions for secrets, venv, cache, and generated data
├── src/
│   ├── ingestion/             # File validation, PDF/DOCX/TXT extraction, image OCR & vision
│   ├── processing/            # Text cleaning and structure-aware chunking
│   ├── indexing/              # Embeddings and ChromaDB persistence
│   ├── knowledge_graph/       # SQLite graph store, entity resolver, extractor, builder (Stage 17)
│   ├── retrieval/             # Dense, BM25S, hybrid RRF, Cross-Encoder reranking, query refiner
│   ├── qa/                    # Grounded LLM synthesis and retrieval-only fallback
│   └── services/              # Library, workspace, collection, version, sync, preview, conversation, Q&A
├── data/
│   ├── uploads/               # Runtime uploaded files (git-ignored)
│   ├── vector_store/          # Persistent ChromaDB storage (git-ignored)
│   └── knowledge_graph/       # Persistent SQLite knowledge graph DB (git-ignored)
├── sample_data/               # Non-confidential test fixtures and preparation plan
├── tests/                     # Pytest suite
└── docs/
    ├── architecture.md        # System architecture and design decisions
    └── implementation_plan.md # Execution plan and status
```
