# Stage 11 — Cross-Encoder Reranking & Query Refinement

## 1. Overview
Stage 11 adds a two-stage retrieval and conservative query-refinement pipeline on top of Stage 10's Dense + BM25S + Reciprocal Rank Fusion (RRF) foundation:
1. **Conservative Query Refinement (`src/retrieval/query_refiner.py`):** Classifies incoming questions into `direct`, `exact_identifier`, `conceptual`, `multi_part`, or `comparison`. Simple `direct` and `exact_identifier` queries take a zero-latency heuristic skip; complex queries invoke local Ollama (`qwen3.5:4b`, `think: false`, JSON schema) to generate up to 2 focused sub-queries while always preserving the original question and all technical identifiers (`<= 3` total queries).
2. **Expanded RRF Candidate Pool (`src/retrieval/hybrid_retriever.py`):** Fuses dense and BM25 candidates across all retrieval queries via `multi_query_reciprocal_rank_fusion` up to `RERANK_CANDIDATE_K` (`20`) deduplicated chunks.
3. **Local Cross-Encoder Reranking (`src/retrieval/reranker.py`):** Lazily loads and caches `cross-encoder/ms-marco-MiniLM-L6-v2` (load time `1.109 s` from local cache), scores `(original_question, chunk_content)` pairs, applies deterministic tie-breaking and exact-identifier protection, and selects the top `RERANK_FINAL_TOP_K` (`5`) chunks.

## 2. Configuration (`config.py` & `.env.example`)
- `RERANKER_ENABLED=true`
- `RERANKER_MODEL_ID=cross-encoder/ms-marco-MiniLM-L6-v2`
- `RERANK_CANDIDATE_K=20`
- `RERANK_FINAL_TOP_K=5`
- `RERANK_BATCH_SIZE=16`
- `RERANK_MAX_LENGTH=512`
- `QUERY_REFINEMENT_ENABLED=true`
- `MAX_RETRIEVAL_QUERIES=3`
- `QUERY_REFINEMENT_TIMEOUT_SECONDS=30`

## 3. Fallback & Safety Guarantees
- **Reranker fallback:** If the CrossEncoder fails to load or infer, `retrieve_hybrid_chunks` preserves Stage 10 RRF ordering, sets `reranker_status="fallback"` and `retrieval_status_label="Hybrid Search (Reranker Fallback)"`, and emits a non-fatal warning.
- **Identifier preservation:** `extract_technical_identifiers` detects CamelCase, dotted, snake_case, and multi-digit numeric identifiers; rewrites dropping them are rejected, and `CrossEncoderReranker` protects exact-identifier chunks from being pushed out of top-`k`.
- **Original question in QA:** `question_service.answer_question()` always passes the original user question to `AnswerGenerator`.

## 4. Benchmark Results (`knowledge_base`, `393` chunks)

| Group | Pipeline | Hit@5 | Precision@5 | Recall@5 | MRR@5 | nDCG@5 | Avg Latency |
|---|---|---|---|---|---|---|---|
| `synthetic_answerable` (`n=15`) | `dense` | `0.9333` | `0.2133` | `0.9333` | `0.9333` | `0.9280` | `15.60 ms` |
| `synthetic_answerable` (`n=15`) | `bm25` | `0.9333` | `0.2133` | `0.9333` | `0.9333` | `0.9280` | `20.33 ms` |
| `synthetic_answerable` (`n=15`) | `hybrid_rrf` | `0.9333` | `0.2133` | `0.9333` | `0.9333` | `0.9333` | `32.26 ms` |
| `synthetic_answerable` (`n=15`) | `hybrid_rerank` | `0.9333` | `0.2133` | `0.9333` | `0.9333` | `0.9333` | `255.41 ms` |
| `synthetic_answerable` (`n=15`) | `hybrid_qr_rerank` | `0.9333` | `0.2133` | `0.9333` | `0.9333` | `0.9333` | `2796.79 ms` |
| `exact_and_numeric` (`n=5`) | `dense` | `0.4000` | `0.1200` | `0.3000` | `0.2400` | `0.2474` | `10.74 ms` |
| `exact_and_numeric` (`n=5`) | `bm25` | `0.8000` | `0.4000` | `0.8000` | `0.7000` | `0.6910` | `22.12 ms` |
| `exact_and_numeric` (`n=5`) | `hybrid_rrf` | `0.8000` | `0.2000` | `0.6000` | `0.4067` | `0.4161` | `35.30 ms` |
| `exact_and_numeric` (`n=5`) | `hybrid_rerank` | `0.8000` | `0.3200` | `0.8000` | `0.8000` | `0.7812` | `270.84 ms` |
| `exact_and_numeric` (`n=5`) | `hybrid_qr_rerank` | `0.8000` | `0.3200` | `0.8000` | `0.8000` | `0.7812` | `312.05 ms` |
| `visual_content` (`n=2`) | all 5 pipelines | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `13.28`–`2173.24 ms` |

- **Unsupported queries (`n=5`):** `dense` `1/5`, `bm25` `3/5`, `hybrid_rrf` `4/5`, `hybrid_rerank` `4/5`, `hybrid_qr_rerank` `4/5` candidate matches; grounded abstention continues to be enforced by `AnswerGenerator`.

## 5. Before / After Ranking Example
**Question:** `"Give me the differences between abstract classes and interfaces."`
- **Before (`hybrid_rrf`):** Rank 1 `500 interview java notes.pdf p.44` (`rrf=0.032018`), Rank 2 `p.44`, Rank 3 `p.16`, Rank 4 `p.79`, Rank 5 `p.81`.
- **After (`hybrid_qr_rerank`):**
  - Query refinement (`ollama_llm`, `3442.60 ms`): `["Give me the differences between abstract classes and interfaces.", "differences between abstract class and interface", "abstract class vs interface implementation rules"]`
  - Search (`113.84 ms`) + CrossEncoder rerank (`280.87 ms`, total `3837.64 ms`):
  - Rank 1 (promoted from pre-rerank rank 6): `500 interview java notes.pdf p.2` (`reranker_score=7.8565`, `rrf=0.070659`)
  - Rank 2 (pre-rerank 7): `p.81` (`reranker_score=3.9211`)
  - Rank 3 (pre-rerank 4): `p.81` (`reranker_score=3.7028`)
  - Rank 4 (pre-rerank 10): `p.80` (`reranker_score=3.3835`)
  - Rank 5 (pre-rerank 8): `p.80` (`reranker_score=3.3264`)
