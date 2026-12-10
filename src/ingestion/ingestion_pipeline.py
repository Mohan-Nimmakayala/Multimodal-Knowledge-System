from src.ingestion.docx_extractor import extract_docx_text
from src.ingestion.file_validator import validate_file
from src.ingestion.image_ocr import extract_image_text
from src.ingestion.pdf_extractor import extract_pdf_text
from src.ingestion.txt_extractor import extract_txt_text


def ingest_file(
    file_name: str,
    file_bytes: bytes,
    max_size_mb: int | None = None,
) -> dict:
    """Validate an uploaded file and route it to the matching text/OCR extractor."""
    validation = validate_file(file_name, file_bytes, max_size_mb=max_size_mb)
    if not validation["valid"]:
        return {
            "success": False,
            "file_name": validation["file_name"],
            "file_type": validation["file_type"],
            "extracted_text": "",
            "content_units": [],
            "metadata": {
                "file_name": validation["file_name"],
                "file_type": validation["file_type"],
                "size_bytes": validation["size_bytes"],
            },
            "warnings": [],
            "error": validation["error"],
        }

    file_type = validation["file_type"]
    clean_name = validation["file_name"]

    if file_type == "pdf":
        return extract_pdf_text(clean_name, file_bytes)
    if file_type == "docx":
        return extract_docx_text(clean_name, file_bytes)
    if file_type == "txt":
        return extract_txt_text(clean_name, file_bytes)
    if file_type in ("png", "jpg"):
        return extract_image_text(clean_name, file_bytes, file_type=file_type)

    return {
        "success": False,
        "file_name": clean_name,
        "file_type": file_type,
        "extracted_text": "",
        "content_units": [],
        "metadata": {"file_name": clean_name, "file_type": file_type},
        "warnings": [],
        "error": f"No extractor available for file type '{file_type}'.",
    }
