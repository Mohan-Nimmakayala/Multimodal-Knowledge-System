import io
from unittest.mock import patch

from PIL import Image

from config import Config
from src.ingestion.image_understanding import (
    analyze_image_visuals_routed,
    validate_visual_structure,
    visual_analysis_to_text,
)
from src.qa.gemini_client import ProviderCallError


def _sample_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (200, 120), color="white").save(buf, format="PNG")
    return buf.getvalue()


def _valid_vision_payload() -> dict:
    return {
        "title": "RAG vs Graph RAG",
        "image_summary": "Compares standard RAG and Graph RAG workflows.",
        "regions": [
            {
                "name": "Graph RAG",
                "summary": "Classifies queries into local or global search.",
                "labels": ["Query classification", "Local search", "Global search"],
            }
        ],
        "visible_text": ["Query classification", "Local search", "Global search"],
        "nodes": [
            {
                "id": "n1",
                "label": "Query classification",
                "details": "Routes specific vs broad queries",
                "region": "Graph RAG",
                "order": "1",
            },
            {
                "id": "n2",
                "label": "Local search",
                "details": "Entity matching and graph traversal",
                "region": "Graph RAG",
                "order": "2",
            },
        ],
        "connections": [
            {
                "source": "n1",
                "target": "n2",
                "label": "Specific query",
                "direction": "forward",
                "certainty": "explicit",
            },
            {
                "source": "n2",
                "target": "n1",
                "label": "",
                "direction": "unclear",
                "certainty": "uncertain",
            },
        ],
        "flows": [
            {
                "region": "Graph RAG",
                "steps": ["User query", "Query classification", "Local search"],
            }
        ],
        "relationships": ["Knowledge graph links entities and community reports."],
        "uncertainties": ["Return arrow between n2 and n1 is faint."],
    }


def test_visual_analysis_to_text_preserves_direction_and_uncertainties():
    text = visual_analysis_to_text(_valid_vision_payload())
    assert "Diagram Title: RAG vs Graph RAG" in text
    assert "Query classification leads to Local search (Specific query)." in text
    assert "[uncertain connection]" in text
    assert "User query -> Query classification -> Local search" in text


def test_analyze_image_visuals_valid_and_error_cases(monkeypatch):
    png = _sample_png_bytes()
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-key")
    monkeypatch.setattr(Config, "GROQ_API_KEY", "")

    with patch(
        "src.ingestion.image_understanding.execute_vision_json_with_failover",
        return_value={
            "data": _valid_vision_payload(),
            "provider": "gemini",
            "model": "gemini-3.6-flash",
            "fallback_triggered": False,
            "primary_error_category": None,
        },
    ):
        ok = analyze_image_visuals_routed("diagram.png", png)
    assert ok["success"] is True
    assert "Query classification leads to Local search" in ok["searchable_text"]

    with patch(
        "src.ingestion.image_understanding.execute_vision_json_with_failover",
        side_effect=ProviderCallError("timeout", "LLM provider request timed out"),
    ):
        to_res = analyze_image_visuals_routed("diagram.png", png)
    assert to_res["success"] is False
    assert to_res["error_category"] == "timeout"

    bad_img = analyze_image_visuals_routed("broken.png", b"not-an-image")
    assert bad_img["success"] is False
    assert bad_img["error_category"] == "invalid_image"

    monkeypatch.setattr(Config, "GEMINI_API_KEY", "")
    no_model = analyze_image_visuals_routed("diagram.png", png)
    assert no_model["success"] is False
    assert no_model["error_category"] == "missing_credentials"

    bad_payload = _valid_vision_payload()
    bad_payload["connections"] = [
        {"source": "n1", "target": "nonexistent_node", "label": "x", "direction": "right", "certainty": "explicit"}
    ]
    try:
        validate_visual_structure(bad_payload)
        assert False, "Expected ValueError for dangling node"
    except ValueError:
        pass
