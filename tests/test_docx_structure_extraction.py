import io

import docx

from src.ingestion.docx_extractor import extract_docx_text


def _build_structured_docx() -> bytes:
    d = docx.Document()
    d.add_heading("Platform Overview", level=1)
    d.add_paragraph("The platform coordinates distributed ingestion.")
    d.add_heading("Pricing Tiers", level=2)
    t1 = d.add_table(rows=3, cols=3)
    t1.rows[0].cells[0].text = "Service"
    t1.rows[0].cells[1].text = "Region"
    t1.rows[0].cells[2].text = "Monthly Price"
    t1.rows[1].cells[0].text = "Standard Worker"
    t1.rows[1].cells[1].text = "us-east"
    t1.rows[1].cells[2].text = "$120"
    t1.rows[2].cells[0].text = "Enterprise GPU"
    t1.rows[2].cells[1].text = "us-west"
    t1.rows[2].cells[2].text = "$480"
    d.add_heading("Security Controls", level=2)
    d.add_paragraph("Enable mTLS and RBAC for all services.", style="List Bullet")

    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_docx_preserves_headings_order_lists_and_tables_without_fake_pages():
    res = extract_docx_text("structured_specs.docx", _build_structured_docx())
    assert res["success"] is True
    assert res["metadata"]["heading_count"] == 3
    assert res["metadata"]["table_count"] == 1

    blocks = res["content_units"][0]["metadata"]["structured_blocks"]
    assert all("page_number" not in b for b in blocks)
    types = [b["content_type"] for b in blocks]
    assert types == ["heading", "paragraph", "heading", "table", "heading", "list_item"]

    table_blk = blocks[3]
    assert table_blk["section_path"] == "Platform Overview > Pricing Tiers"
    assert table_blk["table_index"] == 1
    assert "Monthly Price: $480" in table_blk["text"]
    assert blocks[5]["section_path"] == "Platform Overview > Security Controls"
