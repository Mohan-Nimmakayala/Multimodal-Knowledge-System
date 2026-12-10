# 5–7 Minute Demonstration Script (Target Duration: ~6 Minutes)

## Part 1 — Introduction (0:00 – 0:30, 30s)
- **Spoken:** Introduce the Multimodal Knowledge Intelligence System (NxtWise Project 5). Explain that reference knowledge is often scattered across PDFs, Word docs, text notes, and photographed notices, making manual search slow and keyword search brittle.

## Part 2 — Architecture Overview (0:30 – 1:15, 45s)
- **Visual:** Show the architecture diagram in `README.md` or Slide 5.
- **Spoken:** Walk through the modular pipeline: Streamlit UI → content validation & PDF/DOCX/TXT/Tesseract OCR extraction → Unicode cleaning & token-aware chunking → local `all-MiniLM-L6-v2` embeddings → persistent ChromaDB (`knowledge_base`) → cosine retrieval + citations + retrieval-only fallback.

## Part 3 — Document Upload (1:15 – 2:15, 60s)
- **UI Action:** Open the **Document Upload** tab in Streamlit (`http://localhost:8501`).
- **Demo:** Select `sample_policy.pdf` (or a test TXT/PNG), click **Process & Index Files**, and show the status message (`Successfully indexed` or `Already exists` if duplicate SHA-256) with chunk and vector counts.

## Part 4 — Knowledge Library (2:15 – 3:00, 45s)
- **UI Action:** Switch to the **Knowledge Library** tab.
- **Spoken/UI:** Point out the total document and chunk metrics, origin labels (`Pre-existing Sample` vs `Uploaded`), and two-step confirmation controls for individual removal and collection reset (without deleting the demo collection).

## Part 5 — Supported Question & PDF Citation (3:00 – 4:00, 60s)
- **UI Action:** Switch to **Ask Questions**, enter *"What documents must internship applicants submit?"*, and click **Ask**.
- **Spoken/UI:** Highlight the **Retrieval-Only Result** notice, the exact citation `sample_policy.pdf — Page 1`, and expand the retrieved passage to verify the grounded evidence.

## Part 6 — Multi-Document & Image OCR Evidence (4:00 – 4:45, 45s)
- **UI Action:** Ask *"What are the rules for API keys and credentials?"*.
- **Spoken/UI:** Show that the retriever pulls evidence from both `sample_notice.jpg` (extracted via Tesseract OCR) and `sample_guide.docx`, preserving each source's citation independently.

## Part 7 — Unsupported Question & Insufficient Evidence (4:45 – 5:30, 45s)
- **UI Action:** Ask *"What is the weather forecast in Tokyo tomorrow?"*.
- **Spoken/UI:** Show the explicit **Insufficient evidence** warning and empty citation list—demonstrating that the system does not hallucinate or invent answers when evidence is missing.

## Part 8 — Testing Summary & Conclusion (5:30 – 6:15, 45s)
- **Spoken:** Summarize QA results (58 passing pytest tests, 100% Hit@5 and MRR on the 15-query answerable evaluation subset with 0 false positives on 5 unsupported queries), retrieval-only fallback mode, and key MVP limitations.
