# Product Roadmap — General-Purpose AI Knowledge Assistant (Stages 09–20)

**Product Direction:** General-purpose, local-first AI Knowledge Assistant for multi-format documents, diagrams, and grounded Q&A.  
**Explicit Exclusions:** Dedicated study/learning tools (quiz generation, flashcards, study guides, learning-specific glossaries, and personal study notes) are excluded from this roadmap.

## Stage 09: Local Vision Understanding, Diagram Extraction & Multimodal Retrieval
- **Status:** `COMPLETED`
- **Objective:** Enable understanding of flowcharts, architecture diagrams, and infographics alongside Tesseract OCR.
- **Major Features:** `image_understanding.py` via local Ollama `qwen3.5:4b`, structured JSON sidecars (`data/visual_analysis/`), searchable directional text conversion, dual `image_ocr` + `image_visual_analysis` indexing, provenance labels in UI/prompts.
- **Dependencies:** Stage 08 Ollama integration, Tesseract OCR, ChromaDB.
- **Acceptance Criteria:** Uploaded RAG/Agentic RAG/Graph RAG infographic is retrieved, cited, and explained accurately in prose/steps and comparison tables.

## Stage 10: Hybrid Search — Semantic & Keyword Retrieval
- **Status:** `COMPLETED`
- **Objective:** Combine dense vector search with local BM25S lexical retrieval via Reciprocal Rank Fusion (RRF).
- **Major Features:** `lexical_retriever.py` (`bm25s`, persistent `data/lexical_index/`, SHA-256 fingerprint sync), technical-identifier tokenizer, `hybrid_retriever.py` (RRF, `dense`/`bm25`/`hybrid` modes), updated Retrieval Diagnostics in `app.py`.
- **Dependencies:** Stage 09 ChromaDB collection, `bm25s>=0.3.17`.
- **Acceptance Criteria:** Improved exact-identifier/numeric recall (`Hit@5` `0.60 -> 1.00`) while preserving semantic/visual retrieval and citation integrity.

## Stage 11: Cross-Encoder Reranking & Query Refinement
- **Status:** `COMPLETED`
- **Objective:** Improve top-k precision via local reranking and query rewriting/decomposition.
- **Major Features:** Local `CrossEncoder` reranker (`src/retrieval/reranker.py`, `cross-encoder/ms-marco-MiniLM-L6-v2`), conservative query classification & local Ollama refinement (`src/retrieval/query_refiner.py`), multi-query RRF candidate pool (`RERANK_CANDIDATE_K=20` -> `RERANK_FINAL_TOP_K=5`), exact-identifier protection, and Stage 11 diagnostics in `app.py`.
- **Dependencies:** Stage 10 hybrid retrieval.
- **Acceptance Criteria:** Higher MRR and Precision@k on the evaluation benchmark with bounded latency.

## Stage 12: Structure-Aware Document Processing
- **Status:** `COMPLETED`
- **Objective:** Preserve headings, section hierarchies, lists, tables, code blocks, and scanned-PDF OCR fallback across PDF, DOCX, and TXT ingestion and chunking.
- **Major Features:** `document_structure.py` (`stage12_v1`), PyMuPDF `dict` + `find_tables()` + OCR fallback, `python-docx` body-order headings/tables, TXT Markdown/code/table parsing, structure-aware chunking (`chunker.py`), `reprocess_document()` in `library_service.py`, and Stage 12 citation metadata.
- **Dependencies:** Stage 11 hybrid + CrossEncoder retrieval.
- **Acceptance Criteria:** Tabular and section-scoped queries achieve higher retrieval precision (`Hit@5 0.6667 -> 1.0000`, `MRR@5 0.6667 -> 1.0000`) while preserving legacy ChromaDB compatibility.

## Stage 11: Structured Table & Spreadsheet Ingestion
- **Status:** `PLANNED`
- **Objective:** Support structured tables in PDFs/DOCX and CSV/XLSX files with row/column fidelity.
- **Major Features:** Table extraction to Markdown/JSON, CSV/XLSX ingestion, table-aware chunking without splitting rows mid-record.
- **Dependencies:** Stage 03 chunker, Stage 05 library service.
- **Acceptance Criteria:** Tabular queries retrieve intact rows and cite exact sheet/table sources.

## Stage 12: Hybrid Retrieval (BM25 + Dense Vector) & Reciprocal Rank Fusion
- **Status:** `PLANNED`
- **Objective:** Improve exact-identifier and acronym recall alongside semantic vector search.
- **Major Features:** Local lexical/BM25 index paired with ChromaDB cosine search via Reciprocal Rank Fusion (RRF), configurable weights.
- **Dependencies:** Stage 04 retriever, Stage 06 evaluation suite.
- **Acceptance Criteria:** Measurable improvement on exact-term + paraphrased queries without increasing false positives.

## Stage 13: Cross-Encoder Reranking & Context Compression
- **Status:** `PLANNED`
- **Objective:** Improve top-k precision before sending passages to the LLM.
- **Major Features:** Local lightweight cross-encoder reranker, duplicate/near-duplicate chunk suppression, relevance diagnostics update.
- **Dependencies:** Stage 12 hybrid retrieval.
- **Acceptance Criteria:** Higher MRR and Precision@k on the evaluation benchmark with bounded latency.

## Stage 13: Source Preview & Navigation
- **Status:** `COMPLETED`
- **Objective:** Let users inspect cited PDF pages, DOCX sections/tables, TXT/code files, and original images directly in the UI.
- **Major Features:** `src/services/source_preview_service.py` (safe `file_id` resolution, PyMuPDF page rendering + navigation + non-destructive bbox highlighting, DOCX section/table preview, raw TXT/code preview, original image + provenance-separated OCR/vision preview), `Open Source` citation buttons and bounded `@st.cache_data` page cache in `app.py`.
- **Dependencies:** Stage 12 structured metadata, Streamlit UI.
- **Acceptance Criteria:** Opening a citation resolves the exact original source by `file_id` and navigates to the cited page, section, table, or image.

## Stage 14: Workspaces & Knowledge Collections
- **Status:** `COMPLETED`
- **Objective:** Organize documents into workspaces and knowledge collections with strict pre-retrieval scope isolation and legacy migration.
- **Major Features:** `workspace_service.py` & `collection_service.py` (`data/workspace_manifest.json`), idempotent `migrate_legacy_data()`, ChromaDB `where` + BM25S `weight_mask` pre-filtering, metadata filters (`file_type`, `content_type`, `file_id`), `move_document()`, and sidebar/library/QA UI integration in `app.py`.
- **Dependencies:** Stage 13 source preview, Stage 12 structured metadata.
- **Acceptance Criteria:** Zero cross-workspace and cross-collection contamination (`Hit@5=1.0000`, `MRR@5=1.0000`, `ws_contam=0`, `col_contam=0`) while preserving all 393 migrated chunks.

## Stage 14: Source Document Viewer & Citation Highlighting
- **Status:** `PLANNED`
- **Objective:** Let users inspect cited PDF pages and image regions directly in the UI.
- **Major Features:** In-app PDF page preview, highlighted snippet matching, enhanced image viewer.
- **Dependencies:** Stage 09 library preview, Streamlit UI.
- **Acceptance Criteria:** Clicking a citation previews the exact source page or image.

## Stage 15: Automatic Classification, Incremental Synchronization & Document Versioning
- **Status:** `COMPLETED`
- **Objective:** Add immutable content versioning/restoration, dry-run/apply incremental sync, and local Ollama AI classification with human review and filtering.
- **Major Features:** `document_version_service.py` (`data/document_versions/`), `sync_service.py` (`inspect_library_sync`, `apply_library_sync`), `document_classification_service.py` (`qwen3.5:4b` JSON classification + `save_classification_review`), version-aware `build_citations` & `resolve_source_file`, and UI panels in `app.py`.
- **Dependencies:** Stage 14 workspaces/collections, Stage 13 source preview.
- **Acceptance Criteria:** Historical versions excluded from ordinary retrieval, unchanged documents skipped during sync, `5/5` live Qwen classification accuracy, and user-confirmed metadata preserved.

## Stage 15: Incremental Collection Sync & Folder Watchers
- **Status:** `PLANNED`
- **Objective:** Index and sync local folders automatically without manual re-uploads.
- **Major Features:** Watch-folder configuration, SHA-256 change detection, incremental upsert/delete sync.
- **Dependencies:** Stage 05 `library_service.py`.
- **Acceptance Criteria:** Modified local files update ChromaDB cleanly; deleted files are removed.

## Stage 16: Conversational Assistant & Conversation History
- **Status:** `COMPLETED`
- **Objective:** Provide a persistent, scope-bound multi-turn conversational assistant with follow-up resolution, per-message citation snapshots, and answer styles.
- **Major Features:** `conversation_service.py` (`data/conversations/`), `conversation_context.py` (bounded context window + local Ollama follow-up contextualization), `AnswerGenerator` & `question_service.py` multi-turn grounding + style preferences (`balanced`, `concise`, `detailed`, `structured`), and conversation navigation in `app.py`.
- **Dependencies:** Stage 15 versioning/citations, Stage 14 workspace isolation.
- **Acceptance Criteria:** Multi-turn follow-ups resolve accurately, historical citations stay attached to their original messages and `version_id`s, and cross-workspace contamination remains zero.

## Stage 17: Knowledge Graph Extraction & Construction
- **Status:** `COMPLETED`
- **Objective:** Construct a persistent, provenance-aware local SQLite knowledge graph from indexed current-version ChromaDB chunks without implementing Graph RAG retrieval yet.
- **Major Features:** `src/knowledge_graph/graph_store.py` (`data/knowledge_graph/graph.db` with entities, aliases, directed facts, verbatim evidence spans, entity mentions, extraction runs, schema migrations, and foreign-key integrity), `entity_resolver.py` (technical-identifier-preserving normalization), `graph_extractor.py` (local Ollama `qwen3.5:4b` JSON-schema extraction with untrusted `<chunk>` isolation and verbatim evidence validation), `graph_builder.py` (incremental resumable batch builder and dry-run inspection), lifecycle hooks (`document_version_service.py`, `collection_service.py`, `library_service.py`), and the `Knowledge Graph` tab in `app.py`.
- **Dependencies:** Stage 15 versioning/lifecycle, Stage 14 workspace isolation, Stage 08 Ollama `qwen3.5:4b`.
- **Acceptance Criteria:** Every extracted relationship is backed by a verbatim evidence passage in the source chunk, historical versions are excluded from current-knowledge views, failed chunks are isolated and retryable without breaking RAG, and incremental builds do not duplicate facts or entities.

## Stage 18: Graph RAG — Knowledge Graph Retrieval & Reasoning
- **Status:** `COMPLETED`
- **Objective:** Integrate the Stage 17 SQLite knowledge graph into the retrieval and grounded question-answering pipeline with bounded multi-hop traversal and strict ChromaDB provenance resolution.
- **Major Features:** `graph_query_planner.py` (deterministic-first scoped entity/predicate matching + optional local Qwen query planning), `graph_retriever.py` (bounded cycle-safe traversal up to `GRAPH_MAX_HOPS=2` and authoritative ChromaDB chunk resolution), `hybrid_retriever.py` (`graph` & `hybrid_graph` RRF fusion + Cross-Encoder reranking), `answer_generator.py` & `question_service.py` (direction-preserving `Graph Relationship Context` with per-edge `[C#]` citations), `conversation_service.py` per-turn graph snapshots, and `app.py` retrieval mode selector & `Graph Paths & Evidence` UI.
- **Dependencies:** Stage 17 SQLite knowledge graph, Stage 16 conversation history, Stage 11 Cross-Encoder reranking.
- **Acceptance Criteria:** Graph retrieval stays strictly scoped and current-version-only, multi-hop paths cite independent edge passages without inventing direct claims, and fallback to Hybrid RAG works cleanly when the graph is unavailable.

## Stage 19: Bounded Agentic RAG
- **Status:** `COMPLETED`
- **Objective:** Coordinate existing Dense, BM25S, Hybrid, Graph RAG, and Cross-Encoder capabilities through a bounded deterministic-first agentic retrieval controller.
- **Major Features:** `src/agentic_rag/tool_registry.py` (7 allowlisted internal tools with strict scope enforcement), `retrieval_planner.py` (adaptive strategy selection + graph coverage awareness + bounded subquestions), `evidence_assessor.py` (sufficiency assessment + targeted Round-2 gap filling), `agent_controller.py` (explicit state machine + server-enforced round/tool/candidate/timeout budgets + conventional Hybrid RAG fallback), `conversation_service.py` per-message `agent_diagnostics` snapshots, and `app.py` `Agentic RAG (Bounded)` mode + `Agent Execution Diagnostics` UI.
- **Dependencies:** Stage 18 Graph RAG, Stage 16 conversation history, Stage 11 Cross-Encoder reranking.
- **Acceptance Criteria:** Execution budgets are never exceeded, scope contamination remains zero, early stopping works on sufficient evidence, and conventional RAG fallback protects against controller failures.

## Stage 20: Evaluation Dashboard & Multilingual Retrieval
- **Status:** `COMPLETED`
- **Objective:** Provide persistent local analytics, reproducible evaluation-run tracking, and cross-lingual retrieval across English, Hindi, Telugu, and Tamil.
- **Major Features:** `src/analytics/` (`analytics_store.py`, `telemetry_service.py`, `evaluation_service.py`, `metrics.py`), `Analytics & Evaluation` tab in `app.py`, `multilingual_embedding_service.py` (`intfloat/multilingual-e5-small`), `multilingual_vector_store.py` (`knowledge_base_multilingual` with incremental batching & lifecycle hooks), Unicode-aware BM25S (`lexical_retriever.py`), `language_service.py`, and Tesseract OCR language-pack validation (`image_ocr.py`).
- **Dependencies:** Stages 11–19 retrieval, indexing, lifecycle, and conversation pipelines.
- **Acceptance Criteria:** Analytics never store raw user text by default or block RAG, multilingual vectors stay isolated from the English collection and resolve against authoritative chunks, and cross-lingual retrieval across English/Hindi/Telugu/Tamil is verified.

## Stage 16: Audio & Video Transcription Ingestion
- **Status:** `PLANNED`
- **Objective:** Make meeting recordings and instructional videos searchable with timestamp citations.
- **Major Features:** Local Whisper transcription, timestamped chunk metadata (`HH:MM:SS`), timeline citations.
- **Dependencies:** Stage 03 chunking, Stage 04 citation formatter.
- **Acceptance Criteria:** Audio/video queries return grounded answers with accurate timestamp references.

## Stage 17: Multi-Collection Workspaces & Domain Tagging
- **Status:** `PLANNED`
- **Objective:** Organize large personal or team knowledge bases into isolated topic collections.
- **Major Features:** Workspace switcher, document tags, scoped retrieval filters in ChromaDB.
- **Dependencies:** Stage 05 `library_service.py`.
- **Acceptance Criteria:** Queries scoped to a workspace never leak chunks from other workspaces.

## Stage 18: Retrieval & Answer Quality Evaluation Dashboard
- **Status:** `PLANNED`
- **Objective:** Track retrieval metrics, latency, and grounding regressions over time.
- **Major Features:** Automated benchmark runner UI, Hit@k/MRR trend tracking, citation-failure logging.
- **Dependencies:** Stage 06 evaluation fixtures, Stage 09 multimodal dataset.
- **Acceptance Criteria:** Benchmark runs produce reproducible metric reports inside the app.

## Stage 19: FastAPI Service Layer & CLI Automation
- **Status:** `PLANNED`
- **Objective:** Expose ingestion, library, and Q&A endpoints for headless automation and integrations.
- **Major Features:** Local REST API wrapping `src/services/`, batch CLI ingestion tool, OpenAPI docs.
- **Dependencies:** Decoupled `src/services/` layer.
- **Acceptance Criteria:** Headless clients can index and query the shared ChromaDB store reliably.

## Stage 20: Packaging, Containerization & Production Hardening
- **Status:** `PLANNED`
- **Objective:** Deliver reproducible deployment artifacts and operational safeguards.
- **Major Features:** Dockerfile, health probes, structured logging, configurable auth/RBAC for multi-user environments.
- **Dependencies:** Stages 09–19.
- **Acceptance Criteria:** Clean containerized startup with persisted volumes and passing end-to-end smoke tests.
