# Stage 14 — Workspaces & Knowledge Collections

## 1. Stage 14 Objective
Introduce local single-user **Workspaces** and **Knowledge Collections** with strict pre-retrieval scope filtering across ChromaDB, BM25S, RRF, CrossEncoder reranking, query refinement, QA, and source preview, while migrating all existing indexed documents without data loss.

## 2. Workspace & Collection Data Models
- **Workspace Registry (`data/workspace_manifest.json`):** Managed by `src/services/workspace_service.py` and `src/services/collection_service.py`.
- **Workspace:** `workspace_id` (stable generated `ws_*` or `ws_default`), `name` (case-insensitive unique), `is_default`, `created_at`, `updated_at`.
- **Collection:** `collection_id` (stable generated `col_*` or `col_default`), `workspace_id`, `name` (case-insensitive unique within workspace), `is_default`, `created_at`, `updated_at`.

## 3. Document Ownership & Default Organization
- Every managed document in `data/library_manifest.json` and every chunk in ChromaDB carries `workspace_id` and `collection_id`.
- **Default Organization:** `ws_default` (`Default Workspace`) → `col_default` (`General Knowledge`), created automatically with stable IDs across restarts.

## 4. Legacy-Data Migration
- `migrate_legacy_data()` idempotently backs up `library_manifest.json`, assigns `ws_default`/`col_default` to unscoped manifest entries, and updates ChromaDB records via `collection.update()` without altering chunk IDs or embeddings.
- **Actual `knowledge_base` migration:** `4` managed documents updated in `library_manifest.json`, `393` ChromaDB chunks updated; second run updated `0` manifest entries and `0` ChromaDB records.

## 5. Scoped Retrieval & Metadata Filtering
- **Dense (`retriever.py`, `vector_store.py`):** `build_chroma_where()` applies `workspace_id`, `collection_id`, and optional `metadata_filters` (`file_type`, `content_type`, `file_id`) directly in `collection.query(..., where=...)` before `top_k`.
- **BM25S (`lexical_retriever.py`):** `LexicalIndex.search()` builds a numpy `weight_mask` over `self.records` before `retriever.retrieve(..., k=..., weight_mask=...)`, returning `[]` when `0` records match. `compute_corpus_fingerprint()` includes `workspace_id` and `collection_id`.
- **Hybrid & QA (`hybrid_retriever.py`, `question_service.py`):** Propagates scope and `metadata_filters` through query refinement, dense, BM25S, RRF, CrossEncoder reranking, and `AnswerGenerator`.

## 6. Upload, Movement, Reprocessing & Reset
- `upload_and_index_file()` validates `(workspace_id, collection_id)` and scopes SHA-256 duplicate checks to the target collection.
- `move_document()` updates ChromaDB metadata in-place without re-embedding, updates `library_manifest.json` atomically (rolling back ChromaDB on error), and invalidates BM25S.
- `reprocess_document()` preserves `file_id`, `workspace_id`, and `collection_id`.
- `reset_library()` clears vectors, uploads, visual sidecars, lexical index, and document manifest entries while preserving `workspace_manifest.json`.

## 7. Streamlit UI Integration
`app.py` adds a sidebar **Workspaces & Collections** selector (including `All Collections (Workspace)`), workspace/collection create/rename/empty-delete controls, upload destination display, scoped Library listing with `Move Document`, `Ask Questions` active scope banner + optional `Metadata Filters`, and scope display in `Retrieval Diagnostics`.

## 8. Evaluation & Isolation Results
- **Isolation Benchmark (`4` queries across `Personal/Java`, `Personal/Career`, `Work/Infra`, and `Personal` workspace-wide):**
  - `Hit@5 = 1.0000`, `Recall@5 = 1.0000`, `MRR@5 = 1.0000`, `Avg Latency = 520.78 ms`
  - `cross_workspace_contamination = 0`, `cross_collection_contamination = 0`

## 9. Known Limitations
- Legacy unmanaged ChromaDB chunks without `data/uploads/` entries remain searchable in `ws_default`/`col_default` and display the Stage 13 unavailable-source notice on preview.
- Cross-workspace global search and automatic document classification are intentionally deferred to Stage 15+.
