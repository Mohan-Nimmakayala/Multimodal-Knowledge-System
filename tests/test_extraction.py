import io
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest
from PIL import Image

from src.ingestion.docx_extractor import extract_docx_text
from src.ingestion.image_ocr import extract_image_text, resolve_tesseract_cmd
from src.ingestion.ingestion_pipeline import ingest_file
from src.ingestion.pdf_extractor import extract_pdf_text
from src.ingestion.txt_extractor import extract_txt_text

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
EXPECTED_KEYS = {
    "success",
    "file_name",
    "file_type",
    "extracted_text",
    "content_units",
    "metadata",
    "warnings",
    "error",
}


def _assert_contract(result: dict, expected_name: str, expected_type: str) -> None:
    assert EXPECTED_KEYS.issubset(result.keys())
    assert result["file_name"] == expected_name
    assert result["file_type"] == expected_type
    assert isinstance(result["content_units"], list)
    assert isinstance(result["warnings"], list)
    assert isinstance(result["metadata"], dict)


def test_pdf_extraction_preserves_page_numbers():
    pdf_bytes = (SAMPLE_DIR / "sample_policy.pdf").read_bytes()
    result = extract_pdf_text("sample_policy.pdf", pdf_bytes)

    _assert_contract(result, "sample_policy.pdf", "pdf")
    assert result["success"] is True
    assert result["error"] is None
    assert len(result["content_units"]) == 2

    page_1, page_2 = result["content_units"]
    assert page_1["metadata"]["page_number"] == 1
    assert "Application Requirements" in page_1["text"]
    assert page_2["metadata"]["page_number"] == 2
    assert "Submission Deadlines" in page_2["text"]


def test_pdf_blank_page_reports_warning():
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Page one has selectable text.")
    doc.new_page()  # blank page 2
    pdf_bytes = doc.tobytes()
    doc.close()

    result = extract_pdf_text("partial.pdf", pdf_bytes)
    assert result["success"] is True
    assert len(result["content_units"]) == 1
    assert result["content_units"][0]["metadata"]["page_number"] == 1
    assert any("Page 2" in w for w in result["warnings"])


def test_docx_extraction():
    docx_bytes = (SAMPLE_DIR / "sample_guide.docx").read_bytes()
    result = extract_docx_text("sample_guide.docx", docx_bytes)

    _assert_contract(result, "sample_guide.docx", "docx")
    assert result["success"] is True
    assert "Internship Equipment Setup Guide" in result["extracted_text"]
    assert "Python 3.12" in result["extracted_text"]
    assert result["content_units"][0]["metadata"]["file_name"] == "sample_guide.docx"


def test_txt_extraction_utf8_bom_and_cp1252_fallback():
    txt_bytes = (SAMPLE_DIR / "sample_notes.txt").read_bytes()
    res_sample = extract_txt_text("sample_notes.txt", txt_bytes)
    _assert_contract(res_sample, "sample_notes.txt", "txt")
    assert res_sample["success"] is True
    assert "Retrieval-only fallback mode" in res_sample["extracted_text"]

    bom_bytes = b"\xef\xbb\xbfUTF-8 BOM heading\r\nLine two."
    res_bom = extract_txt_text("bom.txt", bom_bytes)
    assert res_bom["success"] is True
    assert res_bom["extracted_text"].startswith("UTF-8 BOM heading")

    # \x93 and \x94 are smart quotes in cp1252 (invalid in UTF-8)
    cp1252_bytes = b"Policy \x93smart quotes\x94 test."
    res_cp1252 = extract_txt_text("win.txt", cp1252_bytes)
    assert res_cp1252["success"] is True
    assert "smart quotes" in res_cp1252["extracted_text"]
    assert any("cp1252" in w for w in res_cp1252["warnings"])


def test_image_ocr_png_and_jpg():
    if not resolve_tesseract_cmd():
        pytest.skip("Tesseract OCR executable not installed")

    png_bytes = (SAMPLE_DIR / "sample_notice.png").read_bytes()
    res_png = extract_image_text("sample_notice.png", png_bytes, file_type="png")
    _assert_contract(res_png, "sample_notice.png", "png")
    assert res_png["success"] is True, res_png["error"]
    assert "LIBRARY HOURS" in res_png["extracted_text"].upper()
    assert "09:00 AM" in res_png["extracted_text"].upper()

    jpg_bytes = (SAMPLE_DIR / "sample_notice.jpg").read_bytes()
    res_jpg = extract_image_text("sample_notice.jpg", jpg_bytes, file_type="jpg")
    _assert_contract(res_jpg, "sample_notice.jpg", "jpg")
    assert res_jpg["success"] is True, res_jpg["error"]
    assert "SECURITY CHECKLIST" in res_jpg["extracted_text"].upper()
    assert "API" in res_jpg["extracted_text"].upper()


def test_image_ocr_blank_image_returns_warning_and_failure():
    if not resolve_tesseract_cmd():
        pytest.skip("Tesseract OCR executable not installed")

    buf = io.BytesIO()
    Image.new("RGB", (300, 120), color="white").save(buf, format="PNG")
    result = extract_image_text("blank.png", buf.getvalue(), file_type="png")

    assert result["success"] is False
    assert result["warnings"]
    assert "No meaningful printed text" in result["error"]


def test_image_ocr_handles_missing_tesseract_gracefully():
    png_bytes = (SAMPLE_DIR / "sample_notice.png").read_bytes()
    with patch("src.ingestion.image_ocr.resolve_tesseract_cmd", return_value=None):
        result = extract_image_text("sample_notice.png", png_bytes, file_type="png")

    assert result["success"] is False
    assert "Tesseract OCR executable" in result["error"]


def test_unified_ingestion_pipeline_all_formats_and_errors():
    for fname, ftype in (
        ("sample_policy.pdf", "pdf"),
        ("sample_guide.docx", "docx"),
        ("sample_notes.txt", "txt"),
        ("sample_notice.png", "png"),
        ("sample_notice.jpg", "jpg"),
    ):
        res = ingest_file(fname, (SAMPLE_DIR / fname).read_bytes())
        _assert_contract(res, fname, ftype)
        assert res["success"] is True, f"{fname} failed: {res['error']}"
        assert res["extracted_text"]

    bad_ext = ingest_file("notes.md", b"# markdown")
    assert bad_ext["success"] is False
    assert "Unsupported" in bad_ext["error"]

    corrupt_pdf = ingest_file("corrupt.pdf", b"%PDF-1.4\nbroken")
    assert corrupt_pdf["success"] is False
    assert corrupt_pdf["error"]
