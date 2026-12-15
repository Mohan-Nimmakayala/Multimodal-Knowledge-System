# Stage 13 — Source Preview & Navigation

## 1. Stage 13 Objective
Connect every answer citation (`[C#]`) to an integrated local-first preview and navigation experience across PDF, DOCX, TXT, PNG, and JPG/JPEG sources without exposing internal filesystem paths or altering retrieval/QA behavior.

## 2. Existing Citation Architecture
`build_citations()` in `src/retrieval/retriever.py` groups retrieved chunks into `[C1]`, `[C2]`, ... using `(file_id, file_name, file_type, page_number, image_name)` so distinct uploaded files sharing the same display filename remain separate citations, and forwards `file_id`, `block_index`, `content_type`, `section_path`, `table_index`, `row_start`, `row_end`, and `citation_location`.

## 3. Source Identity and File Resolution
`src/services/source_preview_service.py` (`resolve_source_file`) resolves `file_id` strictly through `data/library_manifest.json` rather than guessing from display filenames.

## 4. Source Preview Service
Provides `resolve_source_file()`, `render_pdf_page_preview()`, `build_docx_preview()`, `build_txt_preview()`, and `build_image_preview()`.

## 5. PDF Preview and Navigation
`render_pdf_page_preview()` uses PyMuPDF (`2.2`) to render only the requested 1-based page at `150 DPI` into PNG bytes. `app.py` provides `Previous Page`, `Next Page`, and direct `Page` number controls bounded to `[1, page_count]` of the selected document.

## 6. PDF Highlighting Behavior
When Stage 12 `block_index` or `table_index` geometry is available, `render_pdf_page_preview()` draws a translucent amber/yellow overlay on the rendered PNG image without modifying the uploaded PDF. Legacy or geometry-less citations render a clean page-level preview without inventing bounding boxes.

## 7. OCR Page Preview
Scanned/OCR-derived PDF pages render the original scanned page image alongside its page number without fabricating text coordinates.

## 8. DOCX Section and Table Preview
`build_docx_preview()` reads the original DOCX via `python-docx` (`1.2.0`), provides a section selector, displays structured tables with column headers and cited `row_start`–`row_end` ranges, and never invents PDF-style page numbers. Legacy citations lacking `section_path` display an honest document-level preview notice.

## 9. TXT Preview
`build_txt_preview()` reads the original TXT file preserving line breaks, indentation, Markdown headings, lists, tables, and code blocks, with optional section, block, or line-range navigation.

## 10. Original Image Preview
`build_image_preview()` loads the original uploaded PNG/JPG bytes preserving aspect ratio and dimensions, and renders `OCR-Extracted Text` and `AI-Generated Visual Interpretation` in separate expanders so generated descriptions are never presented as printed image text.

## 11. Citation UI Integration
`app.py` renders an `Open Source` button beside each `[C#]` entry under `Sources Used`, opening the `Source Preview & Navigation` panel below the answer with a `Close Preview` button.

## 12. Multiple-Citation Behavior
Each citation opens its own `file_id` and cited page/section/table independently without mutating the underlying answer or retrieval diagnostics.

## 13. Caching and Session-State Management
`get_cached_pdf_page` (`@st.cache_data(max_entries=32)`) keys rendered pages by `(file_path_str, version_key, page_number, block_index, table_index, dpi)`, where `version_key` incorporates `content_sha256`, `mtime_ns`, and file size so document reprocessing/replacement automatically invalidates stale previews. `selected_citation` and `preview_page_number` are cleared on new questions, document deletion, or collection reset.

## 14. Missing and Stale Source Handling
Missing `file_id` (legacy pre-Stage 05 records), deleted documents, missing files on disk, corrupted files, and unsupported formats return clear warnings without substituting another file of the same name.

## 15. Security Considerations
`resolve_source_file()` verifies `stored_path.resolve().is_relative_to(Config.UPLOAD_DIR.resolve())`, blocking path traversal and arbitrary filesystem access. Internal filesystem paths are never displayed in the UI.

## 16. Tests and User-Flow Verification
Covered by `tests/test_source_preview_service.py`, `tests/test_pdf_source_preview.py`, `tests/test_docx_source_preview.py`, `tests/test_txt_source_preview.py`, `tests/test_image_source_preview.py`, and `tests/test_citation_navigation_integration.py`, plus live `knowledge_base` PDF/image and temporary DOCX/TXT E2E verification.

## 17. Known Limitations
- Pre-existing sample vectors indexed without `data/uploads/` entries or `file_id` manifest records cannot open original file previews and display an honest unavailable notice.
- PDF highlighting requires Stage 12 block/table indices; legacy PDF chunks show page-level previews.

## 18. Future Improvements
- Stage 14+ automated document organization and workspace support.
