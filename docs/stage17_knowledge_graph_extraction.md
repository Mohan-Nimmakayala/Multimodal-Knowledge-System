# Stage 17 — Knowledge Graph Extraction & Construction

## Overview

Stage 17 adds a local, provenance-aware knowledge graph extraction and construction layer on top of the existing ChromaDB vector store (`knowledge_base`). Every extracted entity, relationship, and mention is stored in an embedded SQLite database (`data/knowledge_graph/graph.db`) and strictly grounded in verbatim evidence spans from current-version indexed chunks.

> **Scope boundary:** Stage 17 implements graph extraction, normalization, persistence, incremental building, lifecycle synchronization, and inspection only. Stage 18 Graph RAG retrieval and multi-hop graph QA are intentionally deferred.

## Architecture & Modules

| Module | Responsibility |
|---|---|
| `src/knowledge_graph/entity_resolver.py` | Deterministic entity name/type normalization, predicate canonicalization, invalid-entity filtering, and identity/deduplication keys (`normalize_entity_name`, `normalize_entity_type`, `normalize_predicate`, `is_valid_entity_name`, `build_entity_identity_key`, `build_fact_dedup_key`). Preserves technical punctuation (`java.util.Map`, `getOrDefault`, `ConcurrentModificationException`, `C++`, `.NET`, `Qwen3.5`). |
| `src/knowledge_graph/graph_store.py` | Embedded SQLite `GraphStore` (`PRAGMA foreign_keys = ON`, WAL mode, `graph_schema_migrations`) managing `graph_entities`, `graph_entity_aliases`, `graph_facts`, `graph_fact_evidence`, `graph_entity_mentions`, and `graph_extraction_runs`. |
| `src/knowledge_graph/graph_extractor.py` | Chunk-level extraction (`extract_chunk_graph`, `validate_extraction_result`, `EXTRACTION_SCHEMA_VERSION = "kg_v1"`) via local Ollama (`qwen3.5:4b`, `think: false`, JSON Schema `format` enforcement) with untrusted `<chunk>` data isolation and verbatim evidence-span validation. |
| `src/knowledge_graph/graph_builder.py` | Incremental, resumable builder (`inspect_graph_build`, `build_graph_batch`) reading eligible current-version ChromaDB chunks (`is_current_version != False`), supporting dry-run inspection, bounded batches (`GRAPH_MAX_CHUNKS_PER_RUN=20`), and failed-chunk retries. |
| `src/services/document_version_service.py`, `collection_service.py`, `library_service.py` | Guarded lifecycle hooks (`if Config.GRAPH_DB_PATH.is_file():`) that synchronize version transitions (`set_version_current_status`), collection moves (`update_document_scope`), document removals (`delete_document_graph_data`), and library resets (`reset_graph`) without breaking RAG if graph sync fails. |
| `app.py` (`Knowledge Graph` tab) | Scoped/global graph metrics, `Dry-Run Graph Check`, `Process Next Batch`, `Retry Failed Chunks`, and scoped relationship + verbatim evidence inspector. |

## Provenance & Integrity Guarantees

1. **Verbatim Evidence Validation:** A relationship is persisted only if its `evidence` string is a non-empty verbatim substring of the source chunk (with normalized-whitespace fallback). Unsupported or hallucinated triples are rejected and counted in `rejected_count`.
2. **Version Isolation:** Historical document versions (`is_current_version = False`) are excluded from candidate chunk selection during graph building and from current-knowledge queries via `set_version_current_status()`.
3. **Resumability & Fault Isolation:** Each chunk's extraction run is fingerprinted (`chunk_id`, content hash, `model_id`, `schema_version`) in `graph_extraction_runs`. Failed chunks are recorded with `status='failed'` and skipped on normal incremental runs unless `Retry Failed Chunks` is triggered.
4. **Test Isolation:** Unit and integration tests isolate `Config.GRAPH_DB_PATH` under `tmp_path` so production `data/knowledge_graph/graph.db` is never mutated during test runs.

## Live Local-Qwen (`qwen3.5:4b`) Evaluation

Evaluated on 5 controlled passages (Java technical text, architecture text, Markdown table, no-relation passage, and exact technical identifiers) persisted into a temporary SQLite `GraphStore`:

| Metric | Measured Result |
|---|---|
| Entity Precision / Recall / F1 | `0.9412` / `1.0000` / `0.9697` |
| Relationship Precision / Recall / F1 | `1.0000` / `0.8571` / `0.9231` |
| Relationship Direction Accuracy | `1.0000` |
| Evidence Exact-Match Rate | `1.0000` |
| Rejected Unsupported Relationships | `4` |
| Mean Extraction Latency | `7.528s` / chunk |
| SQLite `PRAGMA integrity_check` | `true` (`16` entities, `6` facts, `6` evidence rows) |
