# Stage 18 — Graph RAG: Knowledge Graph Retrieval & Reasoning

## 1. Objective & Scope

Stage 18 integrates the persistent Stage 17 SQLite knowledge graph (`data/knowledge_graph/graph.db`) as an additional retrieval branch inside the existing Multimodal Knowledge Intelligence System. It supports entity-based lookup, directed relationship lookup, connected-entity discovery, bounded multi-hop traversal (`GRAPH_MAX_HOPS=2`), dense + BM25 + graph Reciprocal Rank Fusion (`hybrid_graph`), Cross-Encoder reranking, and source-grounded multi-hop answer synthesis. Autonomous agents and unbounded graph exploration remain deferred to Stage 19.

## 2. Production Graph Readiness

Inspection of the production environment prior to Stage 18 integration showed:
- `data/knowledge_graph/graph.db` initialized at `schema_version = 1` with 7 tables (`graph_schema_migrations`, `graph_entities`, `graph_entity_aliases`, `graph_facts`, `graph_fact_evidence`, `graph_entity_mentions`, `graph_extraction_runs`).
- ChromaDB `knowledge_base` contained `393` eligible current-version chunks (`0` historical excluded).
- After running a bounded Stage 17 `build_graph_batch(max_chunks=15)` batch on `qwen3.5:4b`, the production graph contains `110` deduplicated entities, `28` validated facts, `28` current-version evidence records (`0` missing ChromaDB chunks, `0` missing ownership), `15` succeeded extraction runs (`0` failed), and `378` remaining pending chunks.

## 3. Graph Query Planning (`src/knowledge_graph/graph_query_planner.py`)

- **Deterministic-First Matching:** `match_scoped_entities()` matches canonical names and aliases against only entities that have current-version mentions or `evidence_validated` facts in the active `(workspace_id, collection_id)` scope. Technical punctuation (`java.util.Map`, `getOrDefault`, `HTTP 404`) is preserved.
- **Intent & Direction Classification:** `_classify_intent_heuristically()` and `_extract_predicate_hints()` classify queries (`entity`, `relationship`, `incoming_relationship`, `outgoing_relationship`, `connected_entities`, `multi_hop`, `comparison`, `general`), select traversal direction (`outgoing`, `incoming`, `both`), and skip graph traversal for `general` verbatim-text queries.
- **Optional Local Qwen Planning:** For complex/multi-hop or unmatched queries, `plan_graph_query()` optionally calls local Ollama (`qwen3.5:4b`, `think: false`, JSON schema) and resolves proposed names strictly against the scoped graph DB while preserving `original_user_question` and `contextualized_retrieval_query`.

## 4. Scoped Traversal, Cycle Prevention & ChromaDB Resolution (`src/knowledge_graph/graph_retriever.py`, `graph_store.py`)

- **Scope & Version Isolation:** `GraphStore.list_scoped_entity_candidates()` and `GraphStore.get_scoped_fact_edges()` filter `ev.is_current_version = 1`, `ev.validation_status = 'evidence_validated'`, `ev.workspace_id`, and `ev.collection_id` before any traversal occurs.
- **Bounded Traversal:** `retrieve_graph_chunks()` runs iterative BFS bounded by `GRAPH_MAX_HOPS=2`, `GRAPH_MAX_SEED_ENTITIES=5`, `GRAPH_MAX_NEIGHBORS_PER_ENTITY=10`, `GRAPH_MAX_PATHS=20`, `GRAPH_MAX_CANDIDATE_CHUNKS=20`, and `GRAPH_TRAVERSAL_TIMEOUT_SECONDS=5`, tracking visited entities and fact IDs to prevent cycles and duplicate paths while preserving edge direction.
- **Authoritative ChromaDB Resolution:** `_resolve_chunks_from_chromadb()` resolves every `source_chunk_id` against `VectorStore`, verifying existence, `is_current_version != False`, workspace/collection ownership, and Stage 14/15 `metadata_filters`. Any multi-hop path with an unresolved edge is rejected.

## 5. Hybrid + Graph Fusion, Reranking & Grounded Generation

- **Fusion (`src/retrieval/hybrid_retriever.py`):** `retrieve_hybrid_chunks()` supports `dense`, `bm25`, `hybrid`, `graph`, and `hybrid_graph`. `multi_query_reciprocal_rank_fusion()` fuses dense, BM25, and graph candidates via RRF (`GRAPH_RRF_WEIGHT=1.0`) without chunk duplication. `graph` mode reports `Graph Unavailable` or `Graph Search (No Evidence)` honestly without falling back to conventional RAG; `hybrid_graph` falls back to `hybrid` with a warning when `graph.db` is unavailable.
- **Cross-Encoder (`src/retrieval/reranker.py`):** Evaluates independent passages against the query and preserves `graph_rank`, `graph_score`, `graph_paths`, and `graph_predicates`.
- **Answer Generation & Conversations (`src/qa/answer_generator.py`, `question_service.py`, `conversation_service.py`):** `_format_graph_relationship_context()` supplies directed graph paths with per-edge `[C#]` citations; `QWEN_SYSTEM_PROMPT` enforces direction preservation, multi-hop separation, and abstention when evidence is insufficient. `graph_paths` and `graph_diagnostics` persist per assistant message in `data/conversations/`.
- **UI (`app.py`):** Adds the Retrieval Mode selector (`Hybrid + Graph`, `Graph Only`, `Hybrid`, `Dense`, `BM25`), `Graph Paths & Evidence` with clickable Stage 13 **Open Source** navigation, and collapsed `Graph Retrieval Diagnostics`.

## 6. Evaluation Results (15-Question Benchmark & Live Qwen Smoke Test)

Evaluated across all 5 retrieval modes on a 15-question controlled dataset (11 positive entity/1-hop/2-hop/comparison/identifier/numeric/visual questions + 4 negative/isolation/historical tests):

| Mode | Hit@5 | Precision@5 | Recall@5 | MRR@5 | nDCG@5 | Mean Latency (ms) |
|---|---|---|---|---|---|---|
| `dense` | `0.7333` | `0.1733` | `0.7333` | `0.7333` | `0.7333` | `79.32` |
| `bm25` | `0.8000` | `0.2400` | `0.8000` | `0.7667` | `0.7754` | `21.58` |
| `hybrid` | `0.7333` | `0.1733` | `0.7333` | `0.7333` | `0.7333` | `80.43` |
| `graph` | `0.9333` | `0.3733` | `0.9333` | `0.9333` | `0.9333` | `11.89` |
| `hybrid_graph` | `0.7333` | `0.1733` | `0.7333` | `0.7333` | `0.7333` | `93.37` |

- **Graph Retrieval Metrics (`graph` & `hybrid_graph`):** Entity Match Rate `1.0000`, Path Retrieval Rate `1.0000`, Direction Accuracy `1.0000`, Provenance Completeness `1.0000`.
- **Live Local-Qwen (`qwen3.5:4b`) 2-Hop Smoke Test (`hybrid_graph`):** `success=True`, `answer_mode="llm_generated"`, `citations_count=3`, `graph_paths_count=3`, `latency_s=29.867s`, accurately explaining the indirect `HybridRetriever -> VectorStore -> ChromaDB v0.6` path across `[C2]` and `[C1]`.

## 7. Known Limitations & Stage 19 Readiness

- Production `graph.db` currently indexes 15 of 393 chunks (`378` pending); users can incrementally process remaining chunks via the **Knowledge Graph** tab.
- Multi-hop traversal is intentionally capped at `GRAPH_MAX_HOPS=2` and deterministic BFS; autonomous multi-step research and agentic planning belong to Stage 19.
