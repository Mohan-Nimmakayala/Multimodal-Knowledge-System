# Stage 08 — Answer Quality, Local Ollama/Qwen Integration & UI Enhancement

**Post-MVP Enhancement** (Preserves all Stage 01–07 architecture, ChromaDB collection, and retrieval pipeline.)

## 1. Original Retrieval-Only Result & User-Reported Problem
When asking *"Give me the differences between abstract classes and interfaces."* against the uploaded `500 interview java notes.pdf` (`363` chunks indexed), the Stage 05/07 retrieval-only interface returned:
- Source references for Pages `2`, `80`, `44`, and `81`.
- Five raw retrieved passage expanders (including two separate entries for Page `44`).
- Raw cosine similarity numbers (`relevance: 0.71`) beside individual passages.
- No synthesized comparison answer or table.

## 2. Why Retrieved Passages Were Not Equivalent to a Synthesized Answer
Retrieval (`retriever.py`) locates top-k semantically similar chunks (`5` chunks across Pages 2, 80, 44, and 81), whereas **answer synthesis** (`answer_generator.py`) reads those chunks and distills them into a concise, structured comparison grounded in the evidence.

## 3. Ollama/Qwen Integration
- **Local environment:** Ollama `0.40.19` running at `http://localhost:11434` with `qwen3.5:2b` (`2.7 GB`) and `qwen3.5:4b` (`3.3 GB`) installed.
- **Configured model:** `qwen3.5:4b` via `src/qa/ollama_client.py` (`POST /api/chat`, `stream: false`, `think: false`, `temperature: 0.1`, `OLLAMA_TIMEOUT_SECONDS=180`).
- **Local-only guard:** Non-local Ollama URLs are blocked unless `OLLAMA_ALLOW_REMOTE=true` is explicitly set.

## 4. Structured Response & Citation Validation
- Every Ollama request supplies `OLLAMA_RESPONSE_SCHEMA` (`status`: `"answered"` | `"insufficient_evidence"`, `answer_markdown`, `citation_ids`, `limitations`).
- `AnswerGenerator` validates both inline `[C#]` markers and `citation_ids` against actual retrieved citations. Malformed JSON, timeouts, missing citations, or unknown `[C99]` markers trigger safe `retrieval_fallback`.

## 5. Improved Answer Layout & Diagnostics
In `app.py`:
1. **Synthesized Answer:** Displayed prominently with Markdown table support and model/timing caption.
2. **Sources Used:** Compact grouped list (`build_citations` groups multiple chunks from the same PDF page under one `[C#]` ID and deduplicates identical excerpt text).
3. **Evidence Excerpts:** Collapsed expandable sections per grouped source.
4. **Retrieval Diagnostics:** Collapsed expander containing rank, citation ID, source, page, cosine-derived similarity (`Cosine-derived retrieval similarity — not answer confidence.`), cosine distance, and chunk ID.

## 6. Core Java PDF Regression Result (`500 interview java notes.pdf`)
- **Query:** `"Give me the differences between abstract classes and interfaces."`
- **Mode:** `llm_generated` | **Provider:** `ollama` | **Model:** `qwen3.5:4b` | **Generation time:** `9.82s`
- **Grouped Citations:**
  - `[C1]` `500 interview java notes.pdf — Page 2` (`1` excerpt)
  - `[C2]` `500 interview java notes.pdf — Page 80` (`1` excerpt)
  - `[C3]` `500 interview java notes.pdf — Page 44` (`2` grouped excerpts)
  - `[C4]` `500 interview java notes.pdf — Page 81` (`1` excerpt)
- **Output:** Produced a clean 5-row Markdown comparison table (`Method Types`, `Access Specifiers`, `Instantiation`, `Inheritance Model`, `Purpose/Role`) with inline `[C1]`–`[C4]` citations and a concise takeaway, with `0` validation warnings.

## 7. Remaining Limitations
- Generation latency depends on local hardware (`9.82s` measured on `qwen3.5:4b` with `think: false`).
- Requires local Ollama server running; otherwise automatically falls back to retrieval-only mode.
