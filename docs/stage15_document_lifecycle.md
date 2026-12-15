# Stage 15 — Automatic Classification, Incremental Synchronization & Document Versioning

## 1. Stage 15 Objective
Add document lifecycle intelligence: immutable content versioning and restoration, dry-run/apply incremental library synchronization, and local Ollama (`qwen3.5:4b`) classification suggestions with human review and retrieval filtering.

## 2. Document Identity & Versioning Model (`src/services/document_version_service.py`)
- **Logical Document (`file_id`):** Remains constant across content replacements, moves, reprocessing, and classification updates.
- **Version Identity (`version_id`):** `v1_initial` for initial uploads/migrated records; `v{N}_{8hex}` for subsequent content versions.
- **Immutable Storage:** Replacement versions are stored under `data/document_versions/<file_id>/<version_id>/<safe_filename>` without overwriting prior versions.
- **Duplicate Content:** SHA-256 matching an active version skips creation (`unchanged`); matching a historical version reactivates it without duplicating bytes or embeddings.

## 3. Versioned ChromaDB & BM25S Indexing
- Versioned chunks use `chunk_id = {file_id}_{version_id}_u{unit}_c{chunk}` and carry `version_id` and `is_current_version`.
- `build_chroma_where()` (`{"is_current_version": {"$ne": False}}`) and `LexicalIndex.search()` (`weight_mask`) exclude historical versions (`is_current_version=False`) from ordinary retrieval while keeping legacy unmanaged records searchable.
- `create_document_version()` stages new chunks with `is_current_version=False` and activates them only after indexing succeeds, preserving the previous active version on any error.
- `restore_document_version()` reactivates a historical version without destroying intervening version history.

## 4. Incremental Synchronization (`src/services/sync_service.py`)
- `inspect_library_sync()` (dry-run) compares `library_manifest.json`, disk files (existence + SHA-256), ChromaDB active chunks, and BM25S corpus fingerprints, classifying into `unchanged`, `modified`, `missing_source`, `index_out_of_sync`, `invalid_manifest_record`, and `unmanaged_files`.
- `apply_library_sync()` skips `unchanged` documents, versions `modified` files, repairs `index_out_of_sync` without creating new content versions, rebuilds stale BM25S indexes without regenerating embeddings, preserves vectors for `missing_source`, and isolates per-document failures.

## 5. Automatic Classification & Human Review (`src/services/document_classification_service.py`)
- `classify_document_with_ollama()` sends a bounded excerpt (filename, headings, representative excerpts) to local `qwen3.5:4b` (`think: false`, JSON schema, `temperature: 0.0`), validating `document_type`, `topics`, `tags` (filtering generic filler tags), and `rationale`.
- `save_classification_review()` supports `accept`, `edit`, `reject`, and `manual` actions, protects `user_confirmed` metadata from being overwritten by reruns, propagates `document_type`, `topics_text`, and `tags_text` to ChromaDB + BM25S, and never alters `workspace_id`, `collection_id`, or `file_id`.
- **Live Qwen (`qwen3.5:4b`) 5-Doc Synthetic Evaluation:** `5/5` (`100%`) `document_type` accuracy (`Specification`, `Policy`, `Report`, `Reference material`, `Manual`), `0%` invalid-output rate, `36 s` total (`~7.2 s/doc`).

## 6. Version-Aware Citations, Previews & UI
- `build_citations()` forwards `version_id`; `resolve_source_file()` resolves historical or current `stored_path` inside `UPLOAD_DIR` / `DOCUMENT_VERSIONS_DIR` with version-specific `version_key` cache keys.
- `app.py` integrates **Incremental Sync Library** (`Dry-Run Sync Check` / `Apply Sync`), **Version History & Replacement** (`Preview`, `Restore`, `Save New Version`), **Classification Review**, and `Document type` / `Topic` / `Tag` retrieval filters.

## 7. Migration & Known Limitations
- `migrate_versioning_data()` idempotently migrated `4` managed documents (`387` managed chunks) in `knowledge_base` to `v1_initial` (`0` changes on second run).
- Individual historical versions cannot be deleted independently (deleting the logical document removes all versions).
