from src.services.source_preview_service import build_docx_preview
from tests.test_docx_structure_extraction import _build_structured_docx


def test_docx_preview_section_table_and_legacy_without_fake_pages(tmp_path):
    docx_path = tmp_path / "specs.docx"
    docx_path.write_bytes(_build_structured_docx())

    # Section + table preview
    res = build_docx_preview(
        docx_path,
        section_path="Platform Overview > Pricing Tiers",
        table_index=1,
        row_start=1,
        row_end=2,
    )
    assert res["success"] is True
    assert res["section_found"] is True
    assert "page_number" not in res
    assert res["cited_table"]["headers"] == ["Service", "Region", "Monthly Price"]
    assert res["cited_table"]["row_end"] == 2

    # Missing section reports section_found=False honestly
    missing = build_docx_preview(docx_path, section_path="Nonexistent Section")
    assert missing["success"] is True
    assert missing["section_found"] is False
    assert missing["blocks"] == []

    # Legacy citation without section_path shows honest notice
    legacy = build_docx_preview(docx_path)
    assert legacy["success"] is True
    assert legacy["legacy_notice"] is not None
