import io
from pathlib import Path

from PIL import Image

from src.ingestion.file_validator import validate_file

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


def test_valid_supported_files_pass():
    expected_types = {
        "sample_policy.pdf": "pdf",
        "sample_guide.docx": "docx",
        "sample_notes.txt": "txt",
        "sample_notice.png": "png",
        "sample_notice.jpg": "jpg",
    }
    for filename, expected_type in expected_types.items():
        data = (SAMPLE_DIR / filename).read_bytes()
        result = validate_file(filename, data)
        assert result["valid"] is True, f"{filename} failed: {result['error']}"
        assert result["file_type"] == expected_type
        assert result["error"] is None


def test_case_insensitive_extensions_and_jpeg_alias():
    png_bytes = (SAMPLE_DIR / "sample_notice.png").read_bytes()
    jpg_bytes = (SAMPLE_DIR / "sample_notice.jpg").read_bytes()

    res_png = validate_file("SCAN_UPPER.PNG", png_bytes)
    res_jpeg = validate_file("Photo.JPEG", jpg_bytes)

    assert res_png["valid"] is True
    assert res_png["file_type"] == "png"
    assert res_jpeg["valid"] is True
    assert res_jpeg["file_type"] == "jpg"


def test_rejects_unsupported_extension():
    result = validate_file("data.csv", b"col1,col2\n1,2\n")
    assert result["valid"] is False
    assert "Unsupported file extension" in result["error"]


def test_rejects_empty_file():
    result = validate_file("empty.txt", b"")
    assert result["valid"] is False
    assert "empty" in result["error"].lower()


def test_rejects_oversized_file():
    oversized = b"A" * (2 * 1024 * 1024)  # 2 MB
    result = validate_file("big.txt", oversized, max_size_mb=1)
    assert result["valid"] is False
    assert "exceeds" in result["error"].lower()


def test_detects_extension_content_mismatch():
    txt_bytes = b"Just plain text pretending to be a PDF."
    pdf_bytes = (SAMPLE_DIR / "sample_policy.pdf").read_bytes()
    png_bytes = (SAMPLE_DIR / "sample_notice.png").read_bytes()

    assert validate_file("fake.pdf", txt_bytes)["valid"] is False
    assert validate_file("fake.docx", txt_bytes)["valid"] is False
    assert validate_file("fake.txt", pdf_bytes)["valid"] is False
    assert validate_file("wrong_ext.jpg", png_bytes)["valid"] is False


def test_rejects_corrupt_files_without_crashing():
    corrupt_pdf = b"%PDF-1.4\n%%corrupt_body_without_xref"
    corrupt_docx = b"PK\x03\x04corrupt_zip_payload"

    buf = io.BytesIO()
    Image.new("RGB", (20, 20), color="white").save(buf, format="PNG")
    corrupt_png = buf.getvalue()[:24]  # truncated PNG

    assert validate_file("broken.pdf", corrupt_pdf)["valid"] is False
    assert validate_file("broken.docx", corrupt_docx)["valid"] is False
    assert validate_file("broken.png", corrupt_png)["valid"] is False
