import json

from PIL import Image

from src.services.source_preview_service import build_image_preview


def test_image_preview_preserves_original_and_separates_provenance(tmp_path):
    img_path = tmp_path / "diagram.png"
    Image.new("RGB", (320, 180), color="white").save(img_path, format="PNG")
    va_path = tmp_path / "va.json"
    va_path.write_text(json.dumps({"image_summary": "Graph RAG pipeline"}), encoding="utf-8")

    citation = {
        "file_name": "diagram.png",
        "passages": [
            {"source_type": "image_ocr", "content": "OCR text line"},
            {"source_type": "image_visual_analysis", "content": "Visual flow description"},
        ],
    }
    res = build_image_preview(img_path, citation=citation, visual_analysis_path=va_path)
    assert res["success"] is True
    assert res["width"] == 320 and res["height"] == 180
    assert res["ocr_passages"] == ["OCR text line"]
    assert res["visual_passages"] == ["Visual flow description"]
    assert res["visual_analysis"]["image_summary"] == "Graph RAG pipeline"

    missing = build_image_preview(tmp_path / "missing.png")
    assert missing["success"] is False
