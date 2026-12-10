# Sample Data Inventory & Verification Plan

All test fixtures in `sample_data/` are **non-confidential synthetic content** generated deterministically by `sample_data/generate_samples.py`.

## Synthetic Sample Files (Created in Stage 02)

1. **`sample_policy.pdf`** (2 pages)
   - Page 1: *NxtWise Demo Policy Document — Section 1: Application Requirements*.
   - Page 2: *Section 2: Submission Deadlines*.
   - Purpose: Verify multi-page `pymupdf` extraction and 1-based `page_number` metadata preservation.
2. **`sample_guide.docx`**
   - Structured paragraphs covering *Internship Equipment Setup Guide* (Python 3.12, Git, `.env` hygiene).
   - Purpose: Verify `python-docx` paragraph extraction and filename metadata.
3. **`sample_notes.txt`**
   - Multi-paragraph UTF-8 text covering supported formats and retrieval-only fallback mode.
   - Purpose: Verify standard-library TXT decoding and paragraph separation.
4. **`sample_notice.png`**
   - High-contrast printed English text (*OFFICE NOTICE: LIBRARY HOURS*).
   - Purpose: Verify PNG validation and Tesseract OCR extraction.
5. **`sample_notice.jpg`**
   - High-contrast printed English text (*SECURITY CHECKLIST*).
   - Purpose: Verify JPG/JPEG validation and Tesseract OCR extraction.

## Edge-Case Fixtures Tested in `tests/`
- Empty files (`0` bytes)
- Unsupported extensions (`.csv`, `.md`)
- Oversized payloads exceeding `max_size_mb`
- Extension/content mismatches (e.g., text bytes with `.pdf`/`.docx`, PDF bytes with `.txt`, PNG bytes with `.jpg`)
- Corrupt PDF, DOCX, and PNG payloads
- Blank PDF page warning and blank image OCR warning
- UTF-8 BOM and `cp1252` fallback decoding
- Missing Tesseract executable handling

## Verification Question Set (for Stage 04+)
- Questions answerable from `sample_policy.pdf` Page 1 vs Page 2 (verifies page citation).
- Questions answerable from `sample_guide.docx` or `sample_notes.txt`.
- Questions answerable only from `sample_notice.png` or `sample_notice.jpg` OCR text.
- Out-of-scope question not present in any file (verifies insufficient-evidence handling).
