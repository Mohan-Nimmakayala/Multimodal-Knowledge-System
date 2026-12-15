# Stage 10 — Hybrid Search: Semantic & Keyword Retrieval

## 1. Why Hybrid Search Was Introduced
Dense embeddings (`all-MiniLM-L6-v2`) excel at semantic paraphrases and conceptual questions, but can rank exact technical identifiers (e.g., `ConcurrentModificationException`, `LinkedHashMap`, `NullPointerException`, numbered section `224`) lower than topically adjacent chunks. Combining dense vector search with BM25 lexical search captures both semantic meaning and exact keywords.

## 2. Dense vs. Sparse Retrieval & Local ChromaDB Assessment
Installed `chromadb 1.5.9` uses a local `PersistentClient` over `data/vector_store/`, which does not provide a local sparse/BM25 hybrid query engine without hosted Chroma Search. Therefore, a dedicated local `bm25s` (`0.3.17`) lexical index is maintained alongside ChromaDB without introducing an external search server.

## 3. BM25S Implementation & Technical Identifier Tokenization
`src/retrieval/lexical_retriever.py` (`tokenize_for_bm25`) tokenizes both indexed ChromaDB chunks and user queries identically:
- Preserves full technical identifiers (`concurrentmodificationexception`, `java.util.map`, `getordefault`, `224`).
- Adds camel-case and separator sub-tokens (`concurrent`, `modification`, `exception`, `java`, `util`, `map`) without stemming.
- Excludes only minimal English grammatical question words (`what`, `is`, `the`, `in`, etc.) so unsupported queries do not match on stopwords alone.

## 4. Lexical-Index Persistence & Synchronization
- **Storage:** `data/lexical_index/` (git-ignored, preserving `.gitkeep`) stores `bm25_model/` and `corpus_records.json` sorted deterministically by `chunk_id`.
- **Synchronization:** A SHA-256 corpus fingerprint over `(chunk_id, content)` detects any upload, re-indexing, replacement, deletion, or reset. `library_service.py` also calls `invalidate_lexical_index()` on mutations. Corrupted or missing lexical files rebuild automatically from ChromaDB without losing vectors.

## 5. Reciprocal Rank Fusion (RRF)
`src/retrieval/hybrid_retriever.py` (`reciprocal_rank_fusion`) fuses top-`20` dense and top-`20` BM25 candidates using:
$$\text{RRF}(d) = \sum_{m \in \{\text{dense}, \text{bm25}\}} \frac{w_m}{k + r_m(d)}$$
with defaults `RRF_K = 60`, `DENSE_RRF_WEIGHT = 1.0`, `BM25_RRF_WEIGHT = 1.0`, `HYBRID_FINAL_TOP_K = 5`, deduplicating by `chunk_id`.

## 6. Score Interpretation & Retrieval Modes
- **Dense similarity:** Cosine-derived vector similarity (`0..1`), filtered by `MIN_RELEVANCE_SCORE = 0.19`.
- **BM25 score:** Unbounded lexical keyword score (`> 0`).
- **RRF score:** Rank-fusion score; none of these values represent answer confidence.
- **Modes:** `RETRIEVAL_MODE` supports `dense`, `bm25`, and `hybrid` (default).

## 7. Benchmark Results (`knowledge_base`, `393` chunks, `BM25_BUILD_TIME = 0.1384s`)

| Category | Mode | Hit@5 | Precision@5 | Recall@5 | MRR | Avg Latency |
|---|---|---|---|---|---|---|
| `synthetic_answerable` (`n=15`) | `dense` | `0.9333` | `0.3322` | `0.9333` | `0.9333` | `16.72 ms` |
| `synthetic_answerable` (`n=15`) | `bm25` | `0.9333` | `0.2667` | `0.9333` | `0.9333` | `25.06 ms` |
| `synthetic_answerable` (`n=15`) | `hybrid` | `0.9333` | `0.2667` | `0.9333` | `0.9333` | `42.91 ms` |
| `exact_and_numeric` (`n=5`) | `dense` | `0.6000` | `0.3200` | `0.6000` | `0.5000` | `12.32 ms` |
| `exact_and_numeric` (`n=5`) | `bm25` | `1.0000` | `0.4000` | `1.0000` | `0.8500` | `26.89 ms` |
| `exact_and_numeric` (`n=5`) | `hybrid` | `1.0000` | `0.4000` | `1.0000` | `0.7500` | `40.06 ms` |
| `visual_content` (`n=2`) | `dense` / `bm25` / `hybrid` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `12.67` / `28.09` / `40.14 ms` |

- **Unsupported queries (`n=5`):** `dense` `1/5`, `bm25` `3/5`, `hybrid` `4/5` candidate matches on the 393-chunk corpus; final grounded abstention remains enforced by `AnswerGenerator`.

## 8. Known Limitations
- Incidental single-word matches in BM25 can pass candidates to `AnswerGenerator` on large corpora, relying on LLM abstention (`insufficient_evidence`) when credentials/Ollama are active.
- Cross-encoder reranking and query rewriting are deferred to Stage 11.
