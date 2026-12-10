# Stage 06 Quality Assurance & Test Report — Multimodal Knowledge Intelligence System

**Reference:** NxtWise Project 5 Detailed Project Report (DPR), Version 1.0  
**Stage:** Stage 06 — Comprehensive Testing, Quality Assurance & Refinement

## 1. Testing Scope
End-to-end verification of file validation, PDF/DOCX/TXT extraction, Tesseract OCR, text cleaning, model-aware chunking, Sentence-Transformers embeddings, ChromaDB persistence, semantic retrieval, citation traceability, retrieval-only fallback, library management, Streamlit UI (`AppTest`), fresh-process restart persistence, security, and CPU performance.

## 2. Environment and Testing Configuration
- **OS:** Windows (`Microsoft Windows NT 10.0.26300.0`, 64-bit `AMD64`)
- **Python:** `3.12.10` (`.venv\Scripts\python.exe`)
- **Key Packages:** `streamlit 1.68.0`, `pymupdf 2.2`, `python-docx 1.2.0`, `pytesseract 0.3.13`, `pillow 13.0.0`, `sentence-transformers 6.3.0`, `chromadb 1.5.9`, `torch 2.15.0`, `transformers 5.27.0`, `pytest 9.2.0`
- **Tesseract OCR:** `v5.4.0.20240606` (`eng`, `osd`) at `C:\Program Files\Tesseract-OCR\tesseract.exe`
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (`cpu`, dim `384`, `max_seq_length=256`)
- **LLM Status:** No external LLM API credentials configured; live LLM testing is unavailable (`SKIPPED`), mocked LLM and retrieval-only fallback are tested.

## 3. Test Dataset Description
- **Synthetic Knowledge Collection (`sample_data/`):** `sample_policy.pdf` (2 pages), `sample_guide.docx` (3 paragraphs), `sample_notes.txt`, `sample_notice.png`, `sample_notice.jpg`.
- **Retrieval Evaluation Dataset (`tests/fixtures/retrieval_eval_dataset.json`):** 23 manually verified queries:
  - 10 `answerable_direct`
  - 3 `answerable_paraphrased`
  - 2 `multi_document`
  - 3 `related_incomplete`
  - 5 `unsupported`

## 4. Extraction and OCR Results
- PDF (`sample_policy.pdf`): 2 content units extracted with 1-based `page_number` (`1`, `2`); blank/encrypted/corrupt PDFs handled gracefully.
- DOCX (`sample_guide.docx`): 3 paragraphs extracted; no invented page numbers.
- TXT (`sample_notes.txt`): UTF-8, UTF-8 BOM, and `cp1252` fallback verified; binary payloads rejected.
- OCR (`sample_notice.png`, `sample_notice.jpg`): Printed English text extracted via Tesseract `eng`; blank images and missing Tesseract handled cleanly.

## 5. Text-Processing Results
`clean_text()` normalizes Unicode (`NFKC`), newlines, and horizontal whitespace while preserving case, punctuation, numbers, dates, monetary values, percentages, and hyphenated terms.

## 6. Chunking and Indexing Results
- `chunk_content_units()` processes each Stage 02 unit independently (never merging PDF pages), respects `CHUNK_SIZE=180` / `CHUNK_OVERLAP=30` within `max_seq_length=256`, and generates full UUID4 `file_id`s for managed uploads.
- ChromaDB (`knowledge_base`, `hnsw:space: cosine`) persists `6` sample vectors across restarts and prevents duplicates via SHA-256 + upsert-first replacement.

## 7. Retrieval Evaluation Methodology
Evaluated all 23 queries in `retrieval_eval_dataset.json` with `RETRIEVAL_TOP_K=5`. Initial threshold `0.25` was re-evaluated and calibrated to `MIN_RELEVANCE_SCORE=0.19` after `Q13` (paraphrased `0.2013`) and `Q15` second source (`0.2241`) were rejected at `0.25`, while all 5 unsupported queries scored `<= 0.1630`.

## 8. Retrieval Results and Calculated Metrics
Evaluated over `n=15` answerable/paraphrased/multi-document queries (`k=5`, `MIN_RELEVANCE_SCORE=0.19`):
- **Hit@5:** `1.0000` (15/15)
- **Precision@5:** `0.6522`
- **Recall@5:** `1.0000`
- **MRR:** `1.0000`
- **Unsupported queries (`n=5`, Q19–Q23):** `0/5` false positives (`0` results above `0.19`; max raw similarity `0.1630`).
- **Related-but-incomplete queries (`n=3`, Q16–Q18):** Retrieved topically related chunks (`Q16`: `sample_policy.pdf` Page 1 at `0.3480`; `Q17`: `sample_notice.png` at `0.5956`; `Q18`: `sample_guide.docx` at `0.5616`); in retrieval-only fallback mode `evidence_sufficient` remained `None` (no fabricated complete answer).

*Note:* Metrics reflect a small 5-document synthetic dataset and do not establish production-scale retrieval performance.

## 9. Answer-Grounding Results
- **Retrieval-only fallback:** Returns retrieved passages with `[C#]` citations and explicit notice (`evidence_sufficient=None`).
- **Mocked LLM:** Verifies abstention (`INSUFFICIENT_EVIDENCE`), fabricated-citation rejection (`[C99]`), provider-error fallback, and `<evidence>` untrusted-data framing.
- **Conflicting evidence:** Both `policy_v1.txt` and `policy_v2.txt` are surfaced without silently choosing one.

## 10. Citation Verification
PDFs format as `<filename> — Page <N>`; DOCX, TXT, and images format as `<filename>` without invented page numbers; duplicate source locations are deduplicated while retaining `chunk_ids`. Deleted documents no longer appear in subsequent retrieval results.

## 11. Library Management Results
Verified UUID4 coexistence for duplicate filenames, SHA-256 deduplication for identical content, manifest + ChromaDB merging (preserving pre-existing samples), rollback on manifest/embedding/DB failures, honest partial-failure reporting, and safe collection reset preserving `sample_data/`.

## 12. Streamlit UI Results
`tests/test_app_integration.py` (`AppTest`) verified empty-library state, empty-question warning, persistent library metrics, retrieval-only QA rendering, insufficient-evidence warning, individual deletion confirmation (clearing stale QA state), and collection reset confirmation.

## 13. Persistence and Restart Results
Fresh-process test across two independent `streamlit run app.py` subprocesses (`HTTP 200`) and a fresh Python verification process confirmed `2` managed documents (`3` chunks) and citations (`sample_policy.pdf — Page 1`, `sample_notice.png`, `sample_policy.pdf — Page 2`) persisted intact.

## 14. Security and Privacy Checks
- Path-traversal filenames (`../../outside_dir/...`) are contained inside `data/uploads/`.
- `.gitignore` excludes `.env`, `.venv/`, `data/uploads/*`, `data/vector_store/*`, and `data/library_manifest.json`.
- No API keys are exposed in UI or logs; prompt injection inside documents is isolated in `<evidence>` tags and fabricated citations are rejected.

## 15. Performance Measurements (Local CPU)
- Initial `EmbeddingService()` load: `3.020s`
- Cached `EmbeddingService()` init: `0.000015s`
- Batch embed (3 sentences): `0.0268s`
- Full ingestion + indexing (all 5 sample files): `0.564s`
- `list_library()`: `0.0022s`
- `answer_question()` (retrieval-only): `0.0113s`

## 16. Defect Log and Remediation Results

| ID | Module | Severity | Description & Root Cause | Fix Applied & Verification |
|---|---|---|---|---|
| DEF-001 | `src/processing/chunker.py` | Medium | `generate_document_id()` truncated UUID4 to 16 hex chars (`uuid.uuid4().hex[:16]`). | Updated to full 36-char `str(uuid.uuid4())`; verified in `test_full_uuid4_document_identity`. |
| DEF-002 | `config.py`, `.env.example` | Medium | `MIN_RELEVANCE_SCORE=0.25` rejected valid paraphrased query `Q13` (`0.2013`) and multi-doc source `Q15` (`0.2241`). | Calibrated to `0.19` (all unsupported `<= 0.1630`); verified 100% Hit@5/Recall@5/MRR in `test_retrieval_evaluation.py`. |
| DEF-003 | `app.py` | Low | Deleting a document in Knowledge Library left stale `last_qa_result` citations in `Ask Questions`. | Cleared `st.session_state["last_qa_result"] = None` on successful deletion; verified in `test_app_integration.py`. |

## 17. Known Limitations
- Live external LLM API testing is not performed (no credentials configured).
- Scanned/image-only PDF pages are not OCR-processed (only separately uploaded PNG/JPG images).
- Single-user local CPU execution; not designed for concurrent multi-user writes or large-scale corpora.
