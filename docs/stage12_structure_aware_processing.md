# Stage 12 — Structure-Aware Document Processing

## 1. Stage 12 Objective
Upgrade document ingestion, cleaning, and chunking so that headings, section hierarchies, lists, tables (headers + row/column relationships), code blocks, and scanned-PDF OCR fallbacks are preserved into ChromaDB and BM25S without breaking legacy indexed data or retrieval/QA behavior.

## 2. Previous Extraction Architecture
Previously, `pdf_extractor.py`, `docx_extractor.py`, and `txt_extractor.py` flattened extracted text into plain strings, ignoring DOCX tables, PDF tables, heading hierarchies, lists, and code blocks, while skipping scanned PDF pages without OCR fallback.

## 3. Structural Extraction Representation
`src/ingestion/document_structure.py` (`STRUCTURE_VERSION = "stage12_v1"`) defines serializable typed blocks (`heading`, `paragraph`, `list_item`, `table`, `code`, `caption`, `ocr_text`, `visual_analysis`) with `block_id`, `content_type`, `text`, `block_order`, `extraction_method`, and optional `page_number`, `section_path`, `heading_level`, `table_id`, `table_index`, `headers`, `rows`, `bbox`.

## 4. PDF Extraction Changes
`src/ingestion/pdf_extractor.py` uses PyMuPDF `2.2` `page.get_text("dict")` for font size, bold weight, monospace detection, running header/footer filtering, and two-column vs. natural reading-order detection (`_order_blocks_reading`).

## 5. PDF Table Extraction
`page.find_tables()` detects bordered PDF tables, deduplicates overlapping text blocks, and formats rows via `format_table_block_text()` / `format_table_row_text()` so column headers remain paired with cell values.

## 6. Scanned PDF Handling
Pages with `< 30` characters of native text and no detected tables fall back to `extract_image_text()` (`pdf_ocr_fallback`, `content_type="ocr_text"`). Native-text pages are never OCR-processed, and OCR pages do not fabricate table structures.

## 7. DOCX Structure Extraction
`src/ingestion/docx_extractor.py` iterates `document.element.body` children in true order (`CT_P` and `CT_Tbl`), preserving `Heading 1..6` hierarchies, list styles, and native `python-docx` (`1.2.0`) tables without inventing PDF-style page numbers.

## 8. TXT Structure Extraction
`src/ingestion/txt_extractor.py` parses explicit Markdown headings, fenced code blocks (preserving indentation), Markdown pipe tables, bulleted/numbered lists, and plain paragraphs without aggressively treating ordinary plain text as Markdown.

## 9. Structure-Aware Chunking
`src/processing/text_cleaner.py` adds `preserve_indentation=True` for code. `src/processing/chunker.py` groups prose within the same `section_path`, prepends concise `[Section: ...]` context, splits large tables deterministically at row boundaries with repeated `Columns:` headers, and splits large code blocks at line boundaries within `CHUNK_SIZE=180` / `max_seq_length=256`.

## 10. Metadata and Citation Changes
Scalar metadata (`content_type`, `section_path`, `block_index`, `table_index`, `row_start`, `row_end`, `citation_location`, `structure_version`) is stored in ChromaDB only where applicable and forwarded through `retriever.py`, `lexical_retriever.py`, `hybrid_retriever.py`, and `build_citations()`.

## 11. Index Synchronization
`reprocess_document()` in `src/services/library_service.py` and `VectorStore.upsert_chunks()` synchronize ChromaDB and invalidate/rebuild the Stage 10 `bm25s` index under `data/lexical_index/`.

## 12. Backward Compatibility
Legacy ChromaDB records (including the `393` existing `knowledge_base` chunks) remain readable; `chunk_content_units` and `retrieve_relevant_chunks` handle missing Stage 12 fields gracefully.

## 13. Test Fixtures
`tests/fixtures/stage12_structured_eval_dataset.json` plus programmatic PDF, DOCX, TXT, and scanned-PDF fixtures in `tests/test_*_structure*.py`.

## 14. Evaluation Methodology & Stage 11 Reconciliation
- **Stage 11 Reconciliation:** Stage 10 (`Recall@5=1.0000`) and Stage 11 (`hybrid_rrf Recall@5=0.6000`, `hybrid_rerank Recall@5=0.8000`) were evaluated on different `exact_and_numeric` label sets (Stage 11 required multi-page recall on verified ChromaDB pages). On the identical Stage 11 set, CrossEncoder reranking improved `MRR@5` from `0.4067` to `0.8000` and `nDCG@5` from `0.4161` to `0.7812`.
- **Stage 12 Evaluation:** Compared plain-text extraction (`BEFORE_STAGE12_PLAIN`) vs. Stage 12 structure-aware extraction (`AFTER_STAGE12_STRUCTURED`) on the 6-query `stage12_structured_eval_dataset.json` using `all-MiniLM-L6-v2` + `bm25s` + `CrossEncoder(ms-marco-MiniLM-L6-v2)`.

## 15. Before-and-After Results
- `BEFORE_STAGE12_PLAIN`: `Hit@5 = 0.6667`, `Precision@5 = 0.1333`, `Recall@5 = 0.6667`, `MRR@5 = 0.6667`, `nDCG@5 = 0.6667`, `Avg Latency = 187.06 ms`.
- `AFTER_STAGE12_STRUCTURED`: `Hit@5 = 1.0000`, `Precision@5 = 0.2333`, `Recall@5 = 1.0000`, `MRR@5 = 1.0000`, `nDCG@5 = 1.0000`, `Avg Latency = 486.92 ms`.
- Legacy `knowledge_base` checks: `ConcurrentModificationException` retrieved `500 interview java notes.pdf p. 116` at Rank 1; `"Explain how Graph RAG works in simple way."` retrieved `e4d255e1-536e-4f66-ab48-e8baa1bdd4a4_2484x3002.png` (`image_visual_analysis`) at Rank 1.

## 16. Known Limitations
- Complex borderless or multi-page spanning PDF tables without explicit grid lines may not be detected by `page.find_tables()` and fall back to text blocks.
- Complex multi-column layouts with irregular spanning boxes fall back to natural coordinate order.
- OCR-fallback pages do not reconstruct structured tables.

## 17. Reprocessing Behavior
`reprocess_document(file_id)` re-extracts from `data/uploads/`, upserts replacement chunks before removing stale IDs (preserving the prior index on any error), updates `structure_version="stage12_v1"` in `data/library_manifest.json`, and invalidates `data/lexical_index/`.

## 18. Future Improvements
- Multi-page table continuation heuristics and Stage 13 source-preview navigation.
