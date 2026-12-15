from src.services.source_preview_service import build_txt_preview
from tests.test_txt_structure_extraction import STRUCTURED_TXT


def test_txt_preview_preserves_indentation_tables_and_line_navigation(tmp_path):
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text(STRUCTURED_TXT, encoding="utf-8")

    res = build_txt_preview(
        txt_path,
        section_path="Service Ports & Utilities > Retry Helper",
        line_start=17,
        line_end=20,
    )
    assert res["success"] is True
    assert "    return min(max_delay, 2 ** attempt)" in res["full_text"]
    assert res["highlighted_block"] is not None
    assert res["line_slice"]["line_start"] == 17
    assert "def compute_backoff_seconds" in res["line_slice"]["text"]
