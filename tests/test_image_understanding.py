import io
from unittest.mock import patch

import requests
from PIL import Image

from src.ingestion.image_understanding import (
    analyze_image_visuals,
    validate_visual_structure,
    visual_analysis_to_text,
)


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


def test_analyze_image_visuals_valid_and_error_cases():
    png = _sample_png_bytes()

    with (
        patch(
            "src.ingestion.image_understanding.check_ollama_health",
            return_value={"status": "ready", "message": "ok"},
        ),
        patch(
            "src.ingestion.image_understanding.call_ollama_vision",
            return_value=_valid_vision_payload(),
        ),
    ):
        ok = analyze_image_visuals("diagram.png", png)
    assert ok["success"] is True
    assert "Query classification leads to Local search" in ok["searchable_text"]

    # Server / model unavailable
    with patch(
        "src.ingestion.image_understanding.check_ollama_health",
        return_value={"status": "server_unavailable", "message": "Ollama down"},
    ):
        down = analyze_image_visuals("diagram.png", png)
    assert down["success"] is False
    assert "Ollama down" in down["error"]

    # Timeout / malformed JSON
    with (
        patch(
            "src.ingestion.image_understanding.check_ollama_health",
            return_value={"status": "ready", "message": "ok"},
        ),
        patch(
            "src.ingestion.image_understanding.call_ollama_vision",
            side_effect=requests.Timeout("Timed out"),
        ),
    ):
        to_res = analyze_image_visuals("diagram.png", png)
    assert to_res["success"] is False
    assert "Timed out" in to_res["error"]

    # Empty visual description
    empty_payload = {
        "title": "",
        "image_summary": "",
        "regions": [],
        "visible_text": [],
        "nodes": [],
        "connections": [],
        "flows": [],
        "relationships": [],
        "uncertainties": [],
    }
    with (
        patch(
            "src.ingestion.image_understanding.check_ollama_health",
            return_value={"status": "ready", "message": "ok"},
        ),
        patch(
            "src.ingestion.image_understanding.call_ollama_vision",
            return_value=empty_payload,
        ),
    ):
        empty_res = analyze_image_visuals("diagram.png", png)
    assert empty_res["success"] is False

    # Invalid image bytes
    bad_img = analyze_image_visuals("broken.png", b"not-an-image")
    assert bad_img["success"] is False

    # Model not installed
    with patch(
        "src.ingestion.image_understanding.check_ollama_health",
        return_value={"status": "model_not_installed", "message": "Model missing"},
    ):
        no_model = analyze_image_visuals("diagram.png", png)
    assert no_model["success"] is False
    assert "Model missing" in no_model["error"]

    # Missing required fields / malformed JSON from call_ollama_vision
    with (
        patch(
            "src.ingestion.image_understanding.check_ollama_health",
            return_value={"status": "ready", "message": "ok"},
        ),
        patch(
            "src.ingestion.image_understanding.call_ollama_vision",
            side_effect=ValueError("Ollama vision output missing required field 'nodes'."),
        ),
    ):
        missing_field = analyze_image_visuals("diagram.png", png)
    assert missing_field["success"] is False
    assert "missing required field" in missing_field["error"]

    # Structural validation rejects dangling connection IDs and single-node graphs
    import pytest
    bad_graph = _valid_vision_payload()
    bad_graph["connections"].append(
        {"source": "n1", "target": "undeclared_node", "label": "", "direction": "forward", "certainty": "explicit"}
    )
    with pytest.raises(ValueError, match="undeclared node IDs"):
        validate_visual_structure(bad_graph)

    single_node = _valid_vision_payload()
    single_node["nodes"] = [single_node["nodes"][0]]
    with pytest.raises(ValueError, match="without individual component nodes"):
        validate_visual_structure(single_node)
