# Stage 09 — Multimodal Quality, Local Vision Understanding & Diagram Retrieval

**Post-MVP Enhancement** (Preserves all Stage 01–08 architecture, ChromaDB collection, and retrieval pipeline; does not introduce a graph database or agent framework.)

## 1. Original Image Ingestion Failure
When querying *"Explain how Graph RAG works in simple way."* after uploading `e4d255e1-536e-4f66-ab48-e8baa1bdd4a4_2484x3002.png` (`file_id`: `27946688-f543-47ac-95a0-8efad91a1d07`), the application returned `insufficient_evidence` citing unrelated passages from `500 interview java notes.pdf` and zero citations to the infographic.

## 2. Root-Cause Findings
Inspection of ChromaDB confirmed the image WAS uploaded, validated, and indexed (`3` chunks, `source_type: image_ocr`), **not** dropped during upload. However, Tesseract OCR read across all three columns simultaneously in horizontal scanlines, producing fragmented mixed-column text without column boundaries, arrow directions, or workflow sequences. Those 3 fragmented OCR chunks scored lower than generic Java PDF chunks and fell outside `top_k=5`.

## 3. OCR vs. Visual Understanding
- **`image_ocr` (`src/ingestion/image_ocr.py`):** Preserved for literal printed text extraction via Tesseract (`eng`).
- **`image_visual_analysis` (`src/ingestion/image_understanding.py`):** Complements OCR using local `qwen3.5:4b` vision to extract diagram title, summary, regions/columns, nodes, directional connections, ordered flows, and uncertainties.
- Both modalities are stored as distinct content units under the same `file_id` and `image_name`, clearly distinguished in prompts and UI provenance labels.

## 4. Ollama Vision Integration
- Verified `qwen3.5:4b` supports base64 `images` on `POST http://localhost:11434/api/chat` (`stream: false`, `think: false`, `VISION_ANALYSIS_SCHEMA`).
- Oversized images (`2484x3002`) are downscaled in memory to max `1600px` (preserving the original file on disk) and run with `num_ctx=16384`, `num_predict=4096` so dense 3-column diagrams complete valid JSON without hitting Ollama's `4096` default context ceiling.

## 5. Structured Diagram Representation & Visual Indexing
`visual_analysis_to_text()` deterministically converts validated vision JSON into directional prose (e.g., `Query classification leads to Local search`) and workflow sequences, which are cleaned, chunked, embedded with `all-MiniLM-L6-v2`, and stored in ChromaDB (`knowledge_base`). Structured vision JSON is persisted as a sidecar under `data/visual_analysis/{file_id}.json` (git-ignored and cleaned up on deletion/reset). Re-indexing `27946688-f543-47ac-95a0-8efad91a1d07` completed in `109.61s` (`6` chunks/vectors total: OCR + visual analysis, `0` warnings) and extracted `3` regions (`RAG`, `Agentic RAG`, `Graph RAG`), `19` connections, and `3` workflows.

## 6. Retrieval, Citation & Provenance Handling
- Every retrieved image chunk carries `source_type` (`image_ocr` or `image_visual_analysis`) and `extraction_method`.
- `AnswerGenerator` labels `<evidence>` blocks with their provenance and forbids presenting AI-generated visual interpretations as verbatim quotations.
- `app.py` displays provenance captions (`OCR extracted text` vs `AI-generated visual interpretation`) inside collapsed grouped **Evidence Excerpts** and includes a **Preview Image** expander in **Knowledge Library**.

## 7. Live Regression-Test Results (`e4d255e1-536e-4f66-ab48-e8baa1bdd4a4_2484x3002.png`)

| Query | Mode | Time | Top Citation | Outcome |
|---|---|---|---|---|
| Explain how Graph RAG works in simple way. | `llm_generated` | `22.04s` | `[C1]` infographic | Synthesized comparison & workflow |
| What is the difference between RAG and Graph RAG? | `llm_generated` | `19.23s` | `[C1]` infographic | Synthesized comparison table |
| How do community reports contribute to the final answer? | `llm_generated` | `11.38s` | `[C1]` infographic | Synthesized 4-row contribution table |
| How does Agentic RAG decide whether to perform retrieval? | `llm_generated` | `24.44s` | `[C1]` infographic | Synthesized Planning/Evaluator table |
| How does Graph RAG identify relevant entities? | `retrieval_fallback` | `13.70s` | `[C1]` infographic | Citation validator caught invalid ref & fell back safely |
| What is the purpose of the knowledge graph in this diagram? | `retrieval_fallback` | `24.96s` | `[C1]` infographic | Citation validator caught invalid ref & fell back safely |

## 8. Known Limitations
- Dense diagram vision indexing takes `~109.6s` on local hardware (`qwen3.5:4b`).
- Vision analysis requires a running local Ollama server; when unavailable, OCR-only indexing and retrieval-only fallback remain operational.
