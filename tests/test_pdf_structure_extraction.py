import io

import pymupdf
from PIL import Image, ImageDraw

from src.ingestion.pdf_extractor import extract_pdf_text


def _build_structured_pdf() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 60), "1. Backend Frameworks", fontsize=18, fontname="helv")
    p1.insert_text((50, 95), "This section summarizes primary backend frameworks.", fontsize=11, fontname="helv")
    p1.insert_text((50, 120), "- Supports dependency injection", fontsize=11, fontname="helv")

    # Draw a real 2x3 bordered table so PyMuPDF find_tables() detects it
    x0, y0, col_w, row_h = 50, 150, 160, 28
    rows_data = [
        ["Framework", "Language", "Primary use"],
        ["Spring Boot", "Java", "Backend APIs"],
        ["FastAPI", "Python", "ML Microservices"],
    ]
    for r_i in range(4):
        y = y0 + r_i * row_h
        p1.draw_line((x0, y), (x0 + 3 * col_w, y))
    for c_i in range(4):
        x = x0 + c_i * col_w
        p1.draw_line((x, y0), (x, y0 + 3 * row_h))
    for r_i, row in enumerate(rows_data):
        for c_i, cell in enumerate(row):
            p1.insert_text((x0 + c_i * col_w + 6, y0 + r_i * row_h + 18), cell, fontsize=10, fontname="helv")

    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 60), "2. Deployment Architecture", fontsize=18, fontname="helv")
    p2.insert_text((50, 95), "Redis caching reduces database query latency.", fontsize=11, fontname="helv")
    return doc.tobytes()


def test_pdf_extracts_headings_lists_tables_and_page_boundaries():
    pdf_bytes = _build_structured_pdf()
    res = extract_pdf_text("structured_guide.pdf", pdf_bytes)

    assert res["success"] is True
    assert len(res["content_units"]) == 2
    assert res["metadata"]["table_count"] >= 1
    assert res["metadata"]["heading_count"] >= 2

    p1_blocks = res["content_units"][0]["metadata"]["structured_blocks"]
    types_p1 = [b["content_type"] for b in p1_blocks]
    assert "heading" in types_p1
    assert "table" in types_p1

    table_blk = [b for b in p1_blocks if b["content_type"] == "table"][0]
    assert table_blk["page_number"] == 1
    assert table_blk["headers"] == ["Framework", "Language", "Primary use"]
    assert "Language: Java" in table_blk["text"]

    p2_blocks = res["content_units"][1]["metadata"]["structured_blocks"]
    assert all(b["page_number"] == 2 for b in p2_blocks)


def test_pdf_two_column_reading_order():
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.insert_text((40, 100), "Left column first paragraph.", fontsize=11)
    page.insert_text((40, 160), "Left column second paragraph.", fontsize=11)
    page.insert_text((340, 100), "Right column first paragraph.", fontsize=11)
    page.insert_text((340, 160), "Right column second paragraph.", fontsize=11)

    res = extract_pdf_text("two_col.pdf", doc.tobytes())
    assert res["success"] is True
    assert res["content_units"][0]["metadata"]["reading_order"] == "two_column"
    txt = res["content_units"][0]["text"]
    assert txt.index("Left column second") < txt.index("Right column first")


def test_scanned_pdf_ocr_fallback():
    img = Image.new("RGB", (600, 180), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((30, 60), "Scanned PDF Policy Notice 2026", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    doc = pymupdf.open()
    page = doc.new_page(width=600, height=180)
    page.insert_image(page.rect, stream=buf.getvalue())

    res = extract_pdf_text("scanned.pdf", doc.tobytes())
    assert res["success"] is True
    assert res["metadata"]["ocr_pages"] == [1]
    blk = res["content_units"][0]["metadata"]["structured_blocks"][0]
    assert blk["content_type"] == "ocr_text"
    assert blk["extraction_method"] == "pdf_ocr_fallback"
    assert "Scanned" in blk["text"] or "Policy" in blk["text"]
