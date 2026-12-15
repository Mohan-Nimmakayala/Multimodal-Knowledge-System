# Stage 20 — Evaluation Dashboard & Multilingual Retrieval

## 1. Analytics & Evaluation Architecture (`src/analytics/`)

- **Local SQLite Store (`src/analytics/analytics_store.py`):** Persists `telemetry_events`, `evaluation_runs`, and `analytics_schema_migrations` (`schema_version = 1`) in `data/analytics/analytics.db` (separate from `data/knowledge_graph/graph.db`).
- **Privacy & Retention (`src/analytics/telemetry_service.py`):** `record_qa_telemetry()` stores only non-sensitive metadata (`run_id`, `query_hash`, `query_type`, `retrieval_mode`, `language`, `duration_ms`, `retrieval_ms`, `rerank_ms`, `generation_ms`, `candidate_count`, `citation_count`, `retrieval_rounds`, `tool_calls_used`, `stop_reason`, `abstained`, `fallback_used`, `success_status`). Raw user questions, answers, prompts, and excerpts are never stored by default. `ANALYTICS_ENABLED=false` disables recording, `prune_old_events()` enforces `ANALYTICS_RETENTION_DAYS=90`, and analytics failures never block RAG.
- **Metrics & Reproducible Evaluation (`src/analytics/metrics.py`, `evaluation_service.py`):** Shared `Hit@5`, `Precision@5` (fixed denominator `k=5`), `Recall@5`, `MRR@5`, `nDCG@5`, and latency (`count`, `avg`, `median`, `p90`, `p95`, `max`) calculations. `run_retrieval_evaluation()` preserves historical runs with dataset checksums and corpus fingerprints; `compare_evaluation_runs()` warns when datasets or corpus fingerprints differ.
- **Streamlit Dashboard (`app.py` -> `Analytics & Evaluation`):** Displays SQLite-aggregated operational metrics, stage latency averages, Agentic RAG efficiency metrics, historical evaluation runs + run comparison, and live production Knowledge Graph + Multilingual Index status with bounded batch indexing.

## 2. Multilingual Embedding, Index & Retrieval (`src/indexing/multilingual_*`)

- **Model Selection (`intfloat/multilingual-e5-small`):** Benchmarked locally on CPU (`dimension=384`, `max_seq_length=512`, `119.28 ms` for 6 texts) with clear positive vs. distractor cosine separation across English (`0.9026` vs `0.7208`), Hindi (`0.8643` vs `0.7459`), Telugu (`0.8424` vs `0.7511`), and Tamil (`0.8513` vs `0.7555`).
- **Separate Vector Index (`MultilingualVectorStore`):** Persists vectors in `knowledge_base_multilingual` without modifying or mixing spaces with the English `knowledge_base` (`all-MiniLM-L6-v2`). Automatically applies E5 `query:` and `passage:` prefixes without mutating stored text.
- **Authoritative Resolution & Lifecycle Sync:** `retrieve_multilingual_chunks()` resolves every candidate `chunk_id` against the authoritative `knowledge_base` collection (verifying existence, `is_current_version`, `workspace_id`, `collection_id`, and metadata filters). Guarded hooks in `collection_service.py`, `document_version_service.py`, and `library_service.py` synchronize moves, version transitions, and deletions.
- **Unicode BM25S (`src/retrieval/lexical_retriever.py`):** `_RAW_TOKEN_RE` supports Devanagari (`\u0900-\u097F`), Telugu (`\u0C00-\u0C7F`), and Tamil (`\u0B80-\u0BFF`) including combining vowel signs while preserving English technical identifiers (`java.util.Map`, `getOrDefault`).
- **Language Service & OCR (`src/services/language_service.py`, `src/ingestion/image_ocr.py`):** `detect_query_language()` identifies `en`, `hi`, `te`, `ta`, and conservative `script_devanagari` locally, guiding `AnswerGenerator` response language while preserving technical identifiers verbatim. `resolve_ocr_languages()` filters `OCR_LANGUAGES` against installed Tesseract packs (`eng` and `osd` installed locally; `hin`, `tel`, `tam` unavailable and skipped with a warning).

## 3. Multilingual Evaluation Results (`tests/fixtures/stage20_multilingual_eval_dataset.json`)

| Model / Method | Query Count | Hit@5 | Precision@5 | Recall@5 | MRR@5 | nDCG@5 | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `all-MiniLM-L6-v2` (English baseline) | 11 | `1.0000` | `0.2000` | `1.0000` | `0.7879` | `0.8420` | `10.81` |
| `intfloat/multilingual-e5-small` | 11 | `1.0000` | `0.2000` | `1.0000` | `1.0000` | `1.0000` | `15.00` |
| `unicode_bm25` (`bm25s`) | 11 | `1.0000` | `0.2000` | `1.0000` | `1.0000` | `1.0000` | `9.43` |

- `intfloat/multilingual-e5-small` achieved `MRR@5 = 1.0000` and `nDCG@5 = 1.0000` across all 11 directions (`en_to_en`, `hi_to_en`, `hi_to_hi`, `en_to_hi`, `te_to_en`, `te_to_te`, `en_to_te`, `ta_to_en`, `ta_to_ta`, `en_to_ta`, `mixed_identifier`).
- **Live Local-Qwen (`qwen3.5:4b`) Hindi-to-English Smoke Test:** `query_language="hi"`, `response_language="hi"`, `latency_s=17.245s`, accurately answering in Hindi from English source `[C1]` while preserving `ArrayList` and `List` verbatim.

## 4. Known Limitations

- Tesseract OCR on this machine only has `eng` and `osd` language packs installed; scanned images in Hindi/Telugu/Tamil require installing `hin`/`tel`/`tam` tessdata packs.
- Multilingual reranking (`BAAI/bge-reranker-v2-m3`) is not enabled by default to preserve CPU/memory headroom; `multilingual` mode relies on `intfloat/multilingual-e5-small` cosine ranking.
