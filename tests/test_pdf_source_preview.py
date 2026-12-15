import io

import pymupdf
from PIL import Image

from src.services.source_preview_service import render_pdf_page_preview
from tests.test_pdf_structure_extraction import _build_structured_pdf


def test_pdf_preview_renders_cited_page_navigation_and_highlighting(tmp_path):
    pdf_path = tmp_path / "guide.pdf"
    pdf_path.write_bytes(_build_structured_pdf())

    # Cited page 2 with block_index=0 (heading)
    p2 = render_pdf_page_preview(pdf_path, page_number=2, block_index=0)
    assert p2["success"] is True
    assert p2["page_number"] == 2
    assert p2["page_count"] == 2
    assert p2["highlighted"] is True
    with Image.open(io.BytesIO(p2["image_bytes"])) as img:
        assert img.size[0] > 0 and img.size[1] > 0

    # Page 1 table highlighting
    p1 = render_pdf_page_preview(pdf_path, page_number=1, table_index=1)
    assert p1["success"] is True
    assert p1["highlighted"] is True

    # Page-only preview when no geometry is provided
    p1_plain = render_pdf_page_preview(pdf_path, page_number=1)
    assert p1_plain["success"] is True
    assert p1_plain["highlighted"] is False

    # Out-of-range page rejected cleanly
    invalid = render_pdf_page_preview(pdf_path, page_number=99)
    assert invalid["success"] is False
    assert "out of range" in invalid["error"]
