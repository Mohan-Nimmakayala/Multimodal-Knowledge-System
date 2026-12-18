import io
import json
from unittest.mock import MagicMock, patch

import pytest
import requests
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.api.dependencies.runtime import get_embedding_service
from backend.api.main import create_app
from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.ingestion.image_understanding import analyze_image_visuals_gemini
from src.ingestion.ingestion_pipeline import ingest_file


def _make_image_bytes(fmt: str = "PNG", text: str = "RAG FLOW", size: tuple[int, int] = (320, 120)) -> bytes:
    img = Image.new("RGB", size, color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), text, fill="black")
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _valid_vision_json() -> str:
    return json.dumps({
        "title": "RAG Architecture",
        "image_summary": "Shows Query flowing into Retriever and LLM.",
        "regions": [{"name": "Pipeline", "summary": "Main flow", "labels": ["Query", "Retriever", "LLM"]}],
        "visible_text": ["Query", "Retriever", "LLM"],
        "nodes": [
            {"id": "n1", "label": "Query", "details": "User input", "region": "Pipeline", "order": "1"},
            {"id": "n2", "label": "Retriever", "details": "Vector search", "region": "Pipeline", "order": "2"},
            {"id": "n3", "label": "LLM", "details": "Answer synthesis", "region": "Pipeline", "order": "3"},
        ],
        "connections": [
            {"source": "n1", "target": "n2", "label": "searches", "direction": "right", "certainty": "explicit"},
            {"source": "n2", "target": "n3", "label": "context", "direction": "right", "certainty": "explicit"},
        ],
        "flows": [{"region": "Pipeline", "steps": ["Query", "Retriever", "LLM"]}],
        "relationships": ["Query leads to Retriever", "Retriever feeds LLM"],
        "uncertainties": [],
    })


def _mock_post_ok(content: str):
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    return resp


class TestGeminiVisionUnit:
    def test_valid_png_and_jpeg_vision_success_and_no_ollama(self, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-vision-secret")
        monkeypatch.setattr(Config, "GEMINI_MODEL", "gemini-3.6-flash")

        for fmt, fname, expected_mime in (
            ("PNG", "diagram.png", "image/png"),
            ("JPEG", "diagram.jpg", "image/jpeg"),
        ):
            img_bytes = _make_image_bytes(fmt=fmt)
            with patch("src.qa.gemini_client.requests.post", return_value=_mock_post_ok(_valid_vision_json())) as m_post:
                res = analyze_image_visuals_gemini(fname, img_bytes)
                assert res["success"] is True
                assert res["provider"] == "gemini"
                assert res["model"] == "gemini-3.6-flash"
                assert "RAG Architecture" in res["searchable_text"]
                assert "Query leads to Retriever" in res["searchable_text"]

                payload = m_post.call_args.kwargs["json"]
                user_parts = payload["messages"][1]["content"]
                assert user_parts[1]["type"] == "image_url"
                assert user_parts[1]["image_url"]["url"].startswith(f"data:{expected_mime};base64,")

    def test_invalid_and_oversized_image_rejected(self, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-vision-secret")
        bad = analyze_image_visuals_gemini("corrupt.png", b"not-an-image")
        assert bad["success"] is False
        assert bad["error_category"] == "invalid_image"

        monkeypatch.setattr(Config, "MAX_FILE_SIZE_MB", 0)
        oversized = analyze_image_visuals_gemini("big.png", _make_image_bytes("PNG"))
        assert oversized["success"] is False
        assert oversized["error_category"] == "oversized_image"

    @pytest.mark.parametrize(
        "mode,expected_cat",
        [
            ("auth_401", "auth_error"),
            ("quota_429", "rate_limit_or_quota"),
            ("timeout", "timeout"),
            ("malformed_json", "malformed_response"),
            ("dangling_nodes", "vision_error"),
        ],
    )
    def test_gemini_vision_errors_and_secret_redaction(self, monkeypatch, mode, expected_cat):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-secret-token-777")
        monkeypatch.setattr(Config, "GEMINI_MODEL", "gemini-3.6-flash")
        png = _make_image_bytes("PNG")

        def _fake_post(*args, **kwargs):
            if mode == "auth_401":
                r = MagicMock()
                r.status_code = 401
                r.raise_for_status.side_effect = requests.exceptions.HTTPError("401", response=r)
                return r
            if mode == "quota_429":
                r = MagicMock()
                r.status_code = 429
                r.raise_for_status.side_effect = requests.exceptions.HTTPError("429", response=r)
                return r
            if mode == "timeout":
                raise requests.exceptions.Timeout("timed out")
            if mode == "malformed_json":
                return _mock_post_ok("{bad json")
            if mode == "dangling_nodes":
                bad_graph = json.loads(_valid_vision_json())
                bad_graph["connections"] = [
                    {"source": "n1", "target": "missing_id", "label": "x", "direction": "right", "certainty": "explicit"}
                ]
                return _mock_post_ok(json.dumps(bad_graph))
            return _mock_post_ok(_valid_vision_json())

        with patch("src.qa.gemini_client.requests.post", side_effect=_fake_post):
            res = analyze_image_visuals_gemini("diagram.png", png)
        assert res["success"] is False
        assert res["error_category"] == expected_cat
        assert "gem-secret-token-777" not in (res["error"] or "")


class TestMultimodalIngestionAndFastAPIUpload:
    def test_ocr_success_with_vision_failure_preserves_ocr(self, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "")
        png = _make_image_bytes("PNG", text="IMPORTANT OCR TEXT")

        with patch(
            "src.ingestion.ingestion_pipeline.extract_image_text",
            return_value={
                "success": True,
                "extracted_text": "IMPORTANT OCR TEXT",
                "content_units": [{"text": "IMPORTANT OCR TEXT", "metadata": {"ocr_confidence": 92.0}}],
                "warnings": [],
                "error": None,
            },
        ):
            res = ingest_file("notice.png", png, enable_vision=True, vision_provider="gemini")
            assert res["success"] is True
            assert res["metadata"]["ocr_success"] is True
            assert res["metadata"]["vision_success"] is False
            assert "IMPORTANT OCR TEXT" in res["extracted_text"]
            assert any("GEMINI_API_KEY" in w for w in res["warnings"])

    def test_ocr_only_and_combined_ocr_plus_gemini_vision(self, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-key")
        png = _make_image_bytes("PNG", text="HEADER")

        with patch(
            "src.ingestion.ingestion_pipeline.extract_image_text",
            return_value={
                "success": True,
                "extracted_text": "HEADER",
                "content_units": [{"text": "HEADER", "metadata": {}}],
                "warnings": [],
                "error": None,
            },
        ), patch("src.qa.gemini_client.requests.post", return_value=_mock_post_ok(_valid_vision_json())) as m_post:
            ocr_only = ingest_file("img.png", png, enable_vision=False, vision_provider="gemini")
            assert ocr_only["success"] is True
            assert ocr_only["metadata"]["vision_success"] is False
            assert len(ocr_only["content_units"]) == 1
            m_post.assert_not_called()

            combined = ingest_file("img.png", png, enable_vision=True, vision_provider="gemini")
            assert combined["success"] is True
            assert combined["metadata"]["ocr_success"] is True
            assert combined["metadata"]["vision_success"] is True
            methods = [u["metadata"]["extraction_method"] for u in combined["content_units"]]
            assert methods == ["tesseract_ocr", "gemini_vision"]
            assert m_post.call_count == 1

    def test_fastapi_upload_respects_vision_flag_and_indexes_visual_chunks(self, tmp_path, monkeypatch):
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(Config, "APP_PROFILE", "local")
        monkeypatch.setattr(Config, "DATA_DIR", data_dir)
        monkeypatch.setattr(Config, "UPLOAD_DIR", data_dir / "uploads")
        monkeypatch.setattr(Config, "DOCUMENT_VERSIONS_DIR", data_dir / "document_versions")
        monkeypatch.setattr(Config, "CHROMA_PERSIST_DIR", data_dir / "vector_store")
        monkeypatch.setattr(Config, "CHROMA_COLLECTION_NAME", "test_vision_kb")
        monkeypatch.setattr(Config, "VISUAL_ANALYSIS_DIR", data_dir / "visual_analysis")
        monkeypatch.setattr(Config, "LEXICAL_INDEX_DIR", data_dir / "lexical_index")
        monkeypatch.setattr(Config, "LIBRARY_MANIFEST_PATH", data_dir / "library_manifest.json")
        monkeypatch.setattr(Config, "WORKSPACE_MANIFEST_PATH", data_dir / "workspace_manifest.json")
        monkeypatch.setattr(Config, "CONVERSATIONS_DIR", data_dir / "conversations")
        monkeypatch.setattr(Config, "GRAPH_DB_PATH", data_dir / "knowledge_graph" / "graph.db")
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-key")
        monkeypatch.setattr(Config, "GEMINI_MODEL", "gemini-3.6-flash")
        monkeypatch.setattr(Config, "ENABLE_IMAGE_VISION", False)
        monkeypatch.setattr(Config, "RERANKER_ENABLED", False)
        monkeypatch.setattr(Config, "GRAPH_RETRIEVAL_ENABLED", False)
        monkeypatch.setattr(Config, "AGENTIC_RAG_ENABLED", False)

        embedder = EmbeddingService()
        app = create_app()
        app.dependency_overrides[get_embedding_service] = lambda: embedder

        png = _make_image_bytes("PNG", text="DIAGRAM")
        with TestClient(app) as client:
            ws_id = client.post("/api/workspaces", json={"name": "VisionWS"}).json()["workspace"]["workspace_id"]
            # 1. Vision disabled by config -> OCR only, no Gemini Vision HTTP call
            with patch(
                "src.ingestion.ingestion_pipeline.extract_image_text",
                return_value={
                    "success": True,
                    "extracted_text": "DIAGRAM OCR",
                    "content_units": [{"text": "DIAGRAM OCR", "metadata": {}}],
                    "warnings": [],
                    "error": None,
                },
            ), patch("src.qa.gemini_client.requests.post") as m_post_disabled:
                r1 = client.post(
                    "/api/documents/upload",
                    files=[("files", ("disabled.png", png, "image/png"))],
                    data={"workspace_id": ws_id},
                )
                assert r1.status_code == 200
                assert r1.json()["succeeded"] == 1
                m_post_disabled.assert_not_called()

            # 2. Explicitly enable Gemini Vision -> both OCR + visual description indexed & searchable
            png2 = _make_image_bytes("PNG", text="RAG ARCHITECTURE DIAGRAM")
            with patch(
                "src.ingestion.ingestion_pipeline.extract_image_text",
                return_value={
                    "success": True,
                    "extracted_text": "DIAGRAM",
                    "content_units": [{"text": "DIAGRAM", "metadata": {}}],
                    "warnings": [],
                    "error": None,
                },
            ), patch(
                "src.qa.gemini_client.requests.post",
                return_value=_mock_post_ok(_valid_vision_json()),
            ) as m_post_enabled:
                r2 = client.post(
                    "/api/documents/upload",
                    files=[("files", ("rag_arch.png", png2, "image/png"))],
                    data={"workspace_id": ws_id, "enable_vision": "true"},
                )
                assert r2.status_code == 200
                assert r2.json()["succeeded"] == 1
                assert r2.json()["results"][0]["chunks_created"] >= 2
                m_post_enabled.assert_called_once()

            # Verify the indexed visual description is searchable via /api/chat/ask
            with patch(
                "src.qa.answer_generator.requests.post",
                return_value=_mock_post_ok("The diagram shows Query flowing to Retriever and LLM [C1]."),
            ):
                chat_r = client.post(
                    "/api/chat/ask",
                    json={"question": "How does Query flow to Retriever in RAG Architecture?", "workspace_id": ws_id},
                )
                assert chat_r.status_code == 200
                assert chat_r.json()["answer_mode"] == "llm_generated"
                assert any(c["file_name"] == "rag_arch.png" for c in chat_r.json()["citations"])
