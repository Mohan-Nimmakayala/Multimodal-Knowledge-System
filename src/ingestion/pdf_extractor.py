import pymupdf


def extract_pdf_text(file_name: str, file_bytes: bytes) -> dict:
    """Extract selectable text page-by-page from a PDF while preserving 1-based page numbers."""
    warnings: list[str] = []
    content_units: list[dict] = []

    if not file_bytes:
        return {
            "success": False,
            "file_name": file_name,
            "file_type": "pdf",
            "extracted_text": "",
            "content_units": [],
            "metadata": {"file_name": file_name, "file_type": "pdf", "page_count": 0},
            "warnings": [],
            "error": f"PDF '{file_name}' is empty.",
        }

    try:
        with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
            if doc.is_encrypted or doc.needs_pass:
                return {
                    "success": False,
                    "file_name": file_name,
                    "file_type": "pdf",
                    "extracted_text": "",
                    "content_units": [],
                    "metadata": {
                        "file_name": file_name,
                        "file_type": "pdf",
                        "page_count": doc.page_count,
                    },
                    "warnings": [],
                    "error": f"PDF '{file_name}' is encrypted and cannot be extracted without a password.",
                }

            page_count = doc.page_count
            if page_count == 0:
                return {
                    "success": False,
                    "file_name": file_name,
                    "file_type": "pdf",
                    "extracted_text": "",
                    "content_units": [],
                    "metadata": {"file_name": file_name, "file_type": "pdf", "page_count": 0},
                    "warnings": [],
                    "error": f"PDF '{file_name}' contains no pages.",
                }

            for page_number, page in enumerate(doc, start=1):
                raw_text = page.get_text("text") or ""
                normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()

                if not normalized:
                    warnings.append(
                        f"Page {page_number} of '{file_name}' contains no selectable text "
                        "(scanned/image-only PDF pages are not OCR-processed in this MVP)."
                    )
                    continue

                content_units.append(
                    {
                        "text": normalized,
                        "metadata": {
                            "file_name": file_name,
                            "file_type": "pdf",
                            "page_number": page_number,
                        },
                    }
                )
    except Exception as exc:
        return {
            "success": False,
            "file_name": file_name,
            "file_type": "pdf",
            "extracted_text": "",
            "content_units": [],
            "metadata": {"file_name": file_name, "file_type": "pdf", "page_count": 0},
            "warnings": warnings,
            "error": f"Failed to extract text from PDF '{file_name}': {exc}",
        }

    if not content_units:
        return {
            "success": False,
            "file_name": file_name,
            "file_type": "pdf",
            "extracted_text": "",
            "content_units": [],
            "metadata": {
                "file_name": file_name,
                "file_type": "pdf",
                "page_count": page_count,
                "extracted_pages": 0,
            },
            "warnings": warnings,
            "error": f"No selectable text could be extracted from '{file_name}'.",
        }

    combined_text = "\n\n".join(unit["text"] for unit in content_units)
    return {
        "success": True,
        "file_name": file_name,
        "file_type": "pdf",
        "extracted_text": combined_text,
        "content_units": content_units,
        "metadata": {
            "file_name": file_name,
            "file_type": "pdf",
            "page_count": page_count,
            "extracted_pages": len(content_units),
        },
        "warnings": warnings,
        "error": None,
    }
