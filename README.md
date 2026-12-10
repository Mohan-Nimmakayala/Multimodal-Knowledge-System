# Multimodal Knowledge Intelligence System

**NxtWise AI/ML Internship — Project 5 (One-Week MVP)**

A local, single-user AI/ML knowledge assistant that ingests text-based documents (`PDF`, `DOCX`, `TXT`) and printed-text images (`PNG`, `JPG`/`JPEG`), indexes their contents into a persistent ChromaDB vector store, and answers natural-language questions grounded in retrieved evidence with traceable source citations.

## A. Problem & Solution

Important reference information is often scattered across PDFs, Word documents, plain text notes, and photographed or screenshotted notices. Manually opening each file and scanning for relevant passages is slow, and basic keyword search misses paraphrased queries. This system validates and extracts text from all five formats (using Tesseract OCR for images), chunks content while preserving source metadata, generates local semantic embeddings, and retrieves relevant passages with exact file and page/image references.

## B. Project Objectives

- Multi-file upload and content-level validation for `PDF`, `DOCX`, `TXT`, `PNG`, and `JPG`/`JPEG`.
- Page-aware PDF extraction, paragraph-aware DOCX extraction, encoding-resilient TXT decoding, and printed-text image OCR.
- Text normalization and model-aware overlapping chunking.
- Local vector embeddings (`sentence-transformers/all-MiniLM-L6-v2`) and persistent ChromaDB storage.
- Semantic retrieval with calibrated relevance filtering and evidence-sufficiency handling.
- Grounded question answering with traceable `[C#]` citations, insufficient-evidence abstention, and DPR-required retrieval-only fallback when no LLM credentials are configured.
- Persistent knowledge library management (listing, individual deletion by `file_id`, and safe collection reset).

## C. MVP Scope

| In Scope (Implemented MVP) | Out of Scope (Post-MVP) |
|---|---|
| Single-user local Streamlit app | Multi-tenant SaaS, SSO, RBAC |
| `PDF`, `DOCX`, `TXT`, `PNG`, `JPG`/`JPEG` | Audio/video transcription & understanding |
| Printed English text OCR (uploaded images) | Scanned/image-only PDF OCR & handwriting |
| Local embeddings & ChromaDB persistence | Complex charts, tables & diagram VQA |
| Retrieval-only fallback + configurable LLM | Custom model training or fine-tuning |

## D. Key Features

- **Multi-File Upload & Validation:** Verifies extension, size limit (`20 MB` default), and actual file signatures/formats to catch corrupt files and extension mismatches.
- **UUID4 Identity & Deduplication:** Assigns each managed upload a full UUID4 `file_id` (allowing distinct files with identical filenames to coexist) and detects identical content via SHA-256.
- **Persistent Vector Store:** Stores chunks, 384-dimensional embeddings, and scalar metadata in ChromaDB (`data/vector_store/`, cosine distance).
- **Grounded QA & Retrieval-Only Fallback:** When `LLM_PROVIDER`, `LLM_API_KEY`, and `LLM_MODEL` are not configured, the system operates in **retrieval-only fallback** mode—displaying retrieved passages and source references without fabricating an AI answer.
- **Insufficient-Evidence Handling:** Queries below the calibrated relevance threshold return a clear insufficient-evidence message.

## E. Technology Stack (Verified Versions)

| Component | Technology | Verified Version |
|---|---|---|
| Language | Python | `3.12.10` |
| UI Framework | Streamlit | `1.68.0` |
| PDF Extraction | PyMuPDF (`pymupdf`) | `2.2` |
| DOCX Extraction | `python-docx` | `1.2.0` |
| Image OCR | Tesseract OCR + `pytesseract` + `Pillow` | `v5.4.0` / `0.3.13` / `13.0.0` |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) + `torch` + `transformers` | `6.3.0` / `2.15.0` / `5.27.0` |
| Vector Database | ChromaDB (`chromadb`) | `1.5.9` |
| Configuration | `python-dotenv` | `1.2.4` |
| Testing | `pytest` | `9.2.0` |

## F. System Architecture

```mermaid
flowchart TD
    UI[Streamlit UI: app.py] --> Upload[Document Upload Tab]
    UI --> Library[Knowledge Library Tab]
    UI --> QA[Ask Questions Tab]

    Upload --> LibSvc[library_service.py]
    LibSvc --> Ing[ingestion_pipeline.py & file_validator.py]
    Ing --> DocExt[PDF / DOCX / TXT Extractors]
    Ing --> ImgOCR[Image OCR: pytesseract + Tesseract]
    DocExt --> Clean[text_cleaner.py & chunker.py]
    ImgOCR --> Clean
    Clean --> Emb[embedding_service.py: all-MiniLM-L6-v2]
    Emb --> DB[(ChromaDB: data/vector_store/)]
    LibSvc --> Manifest[(data/library_manifest.json & data/uploads/)]

    QA --> QASvc[question_service.py]
    QASvc --> Emb
    QASvc --> Ret[retriever.py: Cosine Similarity + Threshold]
    DB --> Ret
    Ret --> Ans[answer_generator.py]
    Ans -->|LLM Configured| LLM[Grounded LLM Answer + Citations]
    Ans -->|No Credentials| FB[Retrieval-Only Fallback + Citations]
    Ans -->|Below Threshold / Abstain| Insuff[Insufficient Evidence Notice]
    LLM --> UI
    FB --> UI
    Insuff --> UI
```

## G. Workflows & Metadata Preservation

1. **Ingestion Workflow:** Uploaded bytes are checked for SHA-256 duplicates, assigned a UUID4 `file_id`, validated by content signature, extracted per page (PDF) or document/image, cleaned (`NFKC`), chunked (`180` tokens, `30` overlap, never crossing PDF page boundaries), embedded (`384`-dim), and upserted into ChromaDB before persisting the source file and manifest.
2. **Question-Answering Workflow:** A natural-language question is embedded with the same model, matched against `knowledge_base` (top-`5`, `MIN_RELEVANCE_SCORE=0.19`), deduplicated into `[C#]` source citations, and routed to either the configured LLM or retrieval-only fallback.
3. **Metadata Preservation:** `file_name`, `file_type`, `file_id`, `chunk_id`, `unit_index`, `chunk_index`, `page_number` (PDF only), and `image_name` (PNG/JPG only) travel intact from extraction to citation rendering.

## H. Project Directory Structure

```text
├── app.py                              # Streamlit UI (Upload, Library, Ask Questions)
├── config.py                           # Centralized environment & runtime configuration
├── requirements.txt                    # Direct runtime dependencies
├── requirements-dev.txt                # Runtime + pytest development dependencies
├── .env.example                        # Non-secret environment template
├── .gitignore                          # Excludes .env, .venv, uploads, vector store, manifest
├── src/
│   ├── ingestion/                      # Validator, PDF/DOCX/TXT extractors, OCR, pipeline
│   ├── processing/                     # Text cleaner & model-aware overlapping chunker
│   ├── indexing/                       # Cached EmbeddingService & persistent VectorStore
│   ├── retrieval/                      # Cosine retriever & deduplicated citation builder
│   ├── qa/                             # Grounded AnswerGenerator & retrieval-only fallback
│   └── services/                       # knowledge_service, library_service, question_service
├── sample_data/                        # Synthetic non-confidential fixtures & demo questions
├── tests/                              # Unit, evaluation, AppTest, failure-recovery, E2E tests
├── docs/                               # Architecture, plan, test report, limitations, demo script
└── presentation/                       # Final PowerPoint deck & slide outline
```

## I. Prerequisites

- **OS:** Windows 10/11 (tested on Windows NT 10.0.26300.0, AMD64)
- **Python:** `3.12.x` (verified with `3.12.10`)
- **Git:** Git for Windows
- **Tesseract OCR:** `v5.x` with English language pack (`eng`)
- **Network (first run only):** Required to download `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face Hub on first execution.

## J. Installation & Setup (PowerShell)

> **Note:** No remote repository URL is configured on this local repository yet. Replace `<REPOSITORY_URL>` with your assigned Git repository URL when cloning.

```powershell
git clone <REPOSITORY_URL>
cd "Multimodal Knowledge Intelligence System"

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
# Optional: include pytest for running the test suite
pip install -r requirements-dev.txt
```

## K. Tesseract OCR Setup (Windows)

```powershell
# Install Tesseract OCR via Windows Package Manager
winget install UB-Mannheim.TesseractOCR

# Verify installation and English language data
tesseract --version
tesseract --list-langs
```

If `tesseract` is not on your system `PATH`, either add its installation folder (`C:\Program Files\Tesseract-OCR`) to `PATH` or set `TESSERACT_CMD` in your `.env` file.

## L. Configuration (`.env.example`)

Copy `.env.example` to `.env` if you wish to override defaults:

- **Core Defaults (no `.env` required):** `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2`, `CHROMA_PERSIST_DIR=data/vector_store`, `CHROMA_COLLECTION_NAME=knowledge_base`, `CHUNK_SIZE=180`, `CHUNK_OVERLAP=30`, `RETRIEVAL_TOP_K=5`, `MIN_RELEVANCE_SCORE=0.19`, `MAX_FILE_SIZE_MB=20`.
- **Optional OCR:** `TESSERACT_CMD`, `OCR_LANGUAGE=eng`.
- **Optional LLM:** `LLM_PROVIDER` (`openai` / `openai_compatible`), `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL`. Leave unset to use retrieval-only fallback mode. Never commit `.env` or real API keys.

## M. Running the Application

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

1. **Document Upload:** Select one or more supported files and click **Process & Index Files**.
2. **Knowledge Library:** Inspect indexed documents, chunk counts, and remove individual items or reset the collection.
3. **Ask Questions:** Submit natural-language questions. In retrieval-only mode (default without LLM credentials), the app clearly displays a retrieval-only notice, source references, and expandable retrieved passages.

## N. Testing Instructions

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

See [docs/test_report.md](docs/test_report.md) for the complete breakdown of unit, integration, `AppTest`, failure-recovery, and retrieval-evaluation tests.

## O. Evaluation & Measured Performance

Retrieval evaluation was conducted on a small, manually verified synthetic dataset (`tests/fixtures/retrieval_eval_dataset.json`, 23 total queries: 15 answerable/paraphrased/multi-document, 3 related-but-incomplete, and 5 unsupported) at `k=5` and `MIN_RELEVANCE_SCORE=0.19`:

- **Hit@5:** `1.0000` (15/15) | **Precision@5:** `0.6522` | **Recall@5:** `1.0000` | **MRR:** `1.0000`
- **Unsupported queries (`n=5`):** `0/5` false positives
- **Local CPU timings:** Model load `3.020s`, indexing all 5 sample files `0.564s`, retrieval-only QA `0.0113s`

*Disclaimer:* These metrics reflect a small 5-document synthetic collection and do not establish production-scale retrieval accuracy.

## P. Security & Privacy

- `.env`, `.venv/`, `data/uploads/*`, `data/vector_store/*`, and `data/library_manifest.json` are excluded via `.gitignore`.
- Uploaded filenames are sanitized and path-checked against `data/uploads/`.
- All sample documents in `sample_data/` are synthetic and non-confidential.
- Uploaded document text is wrapped as untrusted `<evidence>` in LLM prompts.

## Q. Known Limitations & Future Enhancements

See [docs/limitations.md](docs/limitations.md) for the full list of current MVP limitations and post-MVP enhancements.
