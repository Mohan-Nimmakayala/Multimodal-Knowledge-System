import io
from zipfile import BadZipFile

import docx


def extract_docx_text(file_name: str, file_bytes: bytes) -> dict:
    """Extract readable paragraph text from a DOCX file."""
    if not file_bytes:
        return {
            "success": False,
            "file_name": file_name,
            "file_type": "docx",
            "extracted_text": "",
            "content_units": [],
            "metadata": {"file_name": file_name, "file_type": "docx"},
            "warnings": [],
            "error": f"DOCX '{file_name}' is empty.",
        }

    try:
        document = docx.Document(io.BytesIO(file_bytes))
    except (BadZipFile, KeyError, ValueError, Exception) as exc:
        return {
            "success": False,
            "file_name": file_name,
            "file_type": "docx",
            "extracted_text": "",
            "content_units": [],
            "metadata": {"file_name": file_name, "file_type": "docx"},
            "warnings": [],
            "error": f"Failed to open DOCX '{file_name}': {exc}",
        }

    paragraphs = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
    if not paragraphs:
        return {
            "success": False,
            "file_name": file_name,
            "file_type": "docx",
            "extracted_text": "",
            "content_units": [],
            "metadata": {"file_name": file_name, "file_type": "docx", "paragraph_count": 0},
            "warnings": [f"DOCX '{file_name}' contains no readable paragraph text."],
            "error": f"No readable text found in DOCX '{file_name}'.",
        }

    extracted_text = "\n\n".join(paragraphs)
    unit_metadata = {"file_name": file_name, "file_type": "docx"}

    return {
        "success": True,
        "file_name": file_name,
        "file_type": "docx",
        "extracted_text": extracted_text,
        "content_units": [{"text": extracted_text, "metadata": unit_metadata}],
        "metadata": {
            "file_name": file_name,
            "file_type": "docx",
            "paragraph_count": len(paragraphs),
        },
        "warnings": [],
        "error": None,
    }
