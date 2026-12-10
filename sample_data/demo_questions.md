# Demonstration Question Set (`sample_data/`)

All questions below were verified against the 5 synthetic sample files in `sample_data/` (`sample_policy.pdf`, `sample_guide.docx`, `sample_notes.txt`, `sample_notice.png`, `sample_notice.jpg`) in retrieval-only fallback mode.

| # | Question | Category | Expected Behaviour | Expected Source Reference(s) |
|---|---|---|---|---|
| 1 | What documents must internship applicants submit? | Answerable (PDF) | Returns `retrieval_fallback` with Page 1 passage on government ID, transcript, and onboarding form. | `sample_policy.pdf — Page 1` |
| 2 | When are completed onboarding packets due? | Answerable (PDF) | Returns `retrieval_fallback` with Page 2 passage ("within five business days"). | `sample_policy.pdf — Page 2` |
| 3 | What Python version should new team members install? | Answerable (DOCX) | Returns `retrieval_fallback` with Python 3.12 setup passage. | `sample_guide.docx` |
| 4 | What are the library hours and badge access rules? | Answerable (Image OCR) | Returns `retrieval_fallback` with OCR-extracted hours (09:00 AM - 06:00 PM) and badge rule (after 05:00 PM). | `sample_notice.png` |
| 5 | What are the rules for API keys and credentials? | Multi-Source (JPG OCR + DOCX) | Retrieves passages from both the OCR security checklist and the DOCX setup guide. | `sample_notice.jpg`, `sample_guide.docx` |
| 6 | What is the weather forecast in Tokyo tomorrow? | Unsupported | Returns `insufficient_evidence` with empty citations and no fabricated answer. | *(None — Insufficient Evidence)* |
