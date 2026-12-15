# Stage 19 — Bounded Agentic RAG

## 1. Objective & Architectural Principles

Stage 19 introduces a bounded, deterministic-first agentic orchestration layer (`src/agentic_rag/`) on top of the existing ChromaDB, BM25S, Hybrid RRF, Cross-Encoder, Graph RAG, and local Ollama/Qwen pipelines. The controller coordinates retrieval operations dynamically within strict server-enforced budgets, never executes arbitrary code/SQL/shell/filesystem operations, and automatically falls back to conventional Hybrid RAG on unrecoverable controller failures.

## 2. Execution State Machine (`src/agentic_rag/agent_controller.py`)

`run_agentic_rag()` executes an explicit state machine:

`RECEIVE -> CONTEXTUALIZE -> PLAN -> RETRIEVE (Round 1) -> ASSESS -> RETRIEVE_AGAIN (Optional Round 2) -> FUSE -> RERANK -> ANSWER -> PERSIST`

Each run generates a unique `agent_run_id`, tracks `operations`, `trace`, `tool_calls_used`, `retrieval_rounds`, and records an explicit `stop_reason` (`sufficient_evidence`, `reformat_reused_prior_answer`, `max_retrieval_rounds_reached`, `max_tool_calls_reached`, `max_candidate_budget_reached`, `execution_timeout`, `repeated_retrieval_prevented`, `no_new_evidence`, `no_useful_alternative_strategy`, or `controller_error_fallback`).

## 3. Approved Internal Tool Registry (`src/agentic_rag/tool_registry.py`)

Only 7 approved operations are exposed via `InternalToolRegistry`:
`dense_retrieve`, `bm25_retrieve`, `hybrid_retrieve`, `graph_retrieve`, `hybrid_graph_retrieve`, `resolve_evidence`, and `rerank_candidates`.

`validate_tool_request()` rejects unknown tools, forbidden arguments (`workspace_id`, `collection_id`, `metadata_filters`, `file_path`, `sql`, `shell`, `db_path`), and out-of-range `top_k` / `max_hops`. Trusted `(workspace_id, collection_id, metadata_filters)` scope is injected server-side on every call.

## 4. Adaptive Retrieval Planning & Evidence Assessment

- **Planner (`src/agentic_rag/retrieval_planner.py`):** Reuses Stage 16 `classify_follow_up()` / `contextualize_follow_up()`, Stage 11 `classify_query()`, and Stage 18 `plan_graph_query()`. Checks scoped graph coverage before selecting `graph` or `hybrid_graph`, routes exact identifiers to `bm25`/`hybrid`, routes presentation-only reformat follow-ups to `reuse_previous`, and decomposes multi-part/comparison questions within `AGENT_MAX_QUERY_VARIANTS=3`.
- **Assessor (`src/agentic_rag/evidence_assessor.py`):** Evaluates candidate coverage deterministically first (exact identifier presence, subquestion token coverage, graph path completeness) with optional local Qwen (`qwen3.5:4b`) assessment on complex queries, recommending complementary Round-2 retrieval only when a concrete gap exists and never repeating an identical `(tool, query)` pair.

## 5. Execution Budgets (`config.py`, `.env.example`)

- `AGENTIC_RAG_ENABLED=true`
- `AGENT_MAX_RETRIEVAL_ROUNDS=2`
- `AGENT_MAX_TOOL_CALLS=4`
- `AGENT_MAX_TOTAL_CANDIDATES=40`
- `AGENT_MAX_QUERY_VARIANTS=3`
- `AGENT_PLANNER_TIMEOUT_SECONDS=30`
- `AGENT_EVIDENCE_ASSESSMENT_TIMEOUT_SECONDS=20`
- `AGENT_TOTAL_EXECUTION_TIMEOUT_SECONDS=60`
- `AGENT_ENABLE_SECOND_RETRIEVAL=true`

## 6. Evaluation Results (6-Mode Comparison & Live Qwen Demo)

Evaluated on the unchanged 15-question Stage 18 benchmark dataset:

| Mode | Hit@5 | Precision@5 | Recall@5 | MRR@5 | nDCG@5 | Mean Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `dense` | `0.7333` | `0.1733` | `0.7333` | `0.7333` | `0.7333` | `16.93` |
| `bm25` | `0.8000` | `0.2400` | `0.8000` | `0.7667` | `0.7754` | `8.63` |
| `hybrid` | `0.7333` | `0.1733` | `0.7333` | `0.7333` | `0.7333` | `19.92` |
| `graph` | `0.9333` | `0.3733` | `0.9333` | `0.9333` | `0.9333` | `4.12` |
| `hybrid_graph` | `0.7333` | `0.1733` | `0.7333` | `0.7333` | `0.7333` | `25.06` |
| `agentic` | `0.7333` | `0.1733` | `0.7333` | `0.7333` | `0.7333` | `14.72` |

- **Agent Efficiency Metrics (`agentic`):** `avg_retrieval_rounds = 1.067`, `avg_tool_calls = 1.2`, `pct_one_round = 93.33%`, `pct_two_round = 6.67%`, `pct_sufficient_stop = 80.00%`, `pct_planner_fallback = 0.0%`.
- **Live Local-Qwen (`qwen3.5:4b`) Multi-Step Demo:** `status = "Agentic RAG — Graph selected"`, `retrieval_rounds = 1`, `tool_calls_used = 2`, `stop_reason = "sufficient_evidence"`, `citations_count = 2`, `graph_paths_count = 5`, `latency_s = 41.2s`, explaining the 2-hop `HybridRetriever -> VectorStore -> ChromaDB v0.6` connection with `[C2]` and `[C1]` citations.

## 7. Known Limitations & Stage 20 Readiness

- Bounded to 2 retrieval rounds and 4 tool calls by design; open-ended multi-hop research workflows remain out of scope.
- Ready for Stage 20 (Packaging, Containerization & Production Hardening).
