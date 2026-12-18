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
from src.ingestion.image_understanding import analyze_image_visuals_routed
from src.ingestion.ingestion_pipeline import ingest_file
from src.qa.gemini_client import ProviderCallError
from src.qa.provider_router import (
    execute_json_with_failover,
    execute_text_with_failover,
)
from src.services.conversation_service import get_conversation


def _mock_ok(content: str):
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    return resp


def _mock_http_err(status_code: int):
    resp = MagicMock()
    resp.status_code = status_code
    resp.raise_for_status.side_effect = requests.exceptions.HTTPError(
        f"HTTP {status_code}", response=resp
    )
    return resp


def _make_router_mock(gemini_handler, groq_handler=None):
    calls = {"gemini": 0, "groq": 0}

    def _side_effect(url, *args, **kwargs):
        if "generativelanguage.googleapis.com" in url:
            calls["gemini"] += 1
            return (
                gemini_handler(url, *args, **kwargs)
                if (callable(gemini_handler) and not isinstance(gemini_handler, MagicMock))
                else gemini_handler
            )
        if "api.groq.com" in url:
            calls["groq"] += 1
            if groq_handler is None:
                raise AssertionError("Groq should not have been called")
            return (
                groq_handler(url, *args, **kwargs)
                if (callable(groq_handler) and not isinstance(groq_handler, MagicMock))
                else groq_handler
            )
        raise AssertionError(f"Unexpected URL: {url}")

    return _side_effect, calls


def _make_png(text: str = "FLOW") -> bytes:
    img = Image.new("RGB", (240, 100), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((15, 35), text, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _valid_vision_payload() -> str:
    return json.dumps({
        "title": "System Flow",
        "image_summary": "Client calls API.",
        "regions": [{"name": "Core", "summary": "Main flow", "labels": ["Client", "API"]}],
        "visible_text": ["Client", "API"],
        "nodes": [
            {"id": "n1", "label": "Client", "details": "Browser", "region": "Core", "order": "1"},
            {"id": "n2", "label": "API", "details": "FastAPI", "region": "Core", "order": "2"},
        ],
        "connections": [
            {"source": "n1", "target": "n2", "label": "HTTP", "direction": "right", "certainty": "explicit"}
        ],
        "flows": [{"region": "Core", "steps": ["Client", "API"]}],
        "relationships": ["Client calls API"],
        "uncertainties": [],
    })


class TestProviderRouterTextAndJSON:
    def test_gemini_succeeds_without_invoking_groq(self, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-secret-1")
        monkeypatch.setattr(Config, "GROQ_API_KEY", "groq-secret-1")
        monkeypatch.setattr(Config, "LLM_PRIMARY_PROVIDER", "gemini")
        monkeypatch.setattr(Config, "LLM_FALLBACK_PROVIDER", "groq")
        monkeypatch.setattr(Config, "LLM_FAILOVER_ENABLED", True)

        side_eff, calls = _make_router_mock(_mock_ok("Gemini reply"))
        with patch("requests.post", side_effect=side_eff):
            res = execute_text_with_failover("sys", "usr")
            assert res["content"] == "Gemini reply"
            assert res["provider"] == "gemini"
            assert res["fallback_triggered"] is False
            assert res["primary_error_category"] is None
            assert calls == {"gemini": 1, "groq": 0}

    def test_missing_gemini_key_uses_groq_directly(self, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "")
        monkeypatch.setattr(Config, "GROQ_API_KEY", "groq-secret-1")
        monkeypatch.setattr(Config, "GROQ_TEXT_MODEL", "llama-3.3-70b-versatile")
        monkeypatch.setattr(Config, "LLM_FAILOVER_ENABLED", True)

        side_eff, calls = _make_router_mock(None, _mock_ok("Groq reply"))
        with patch("requests.post", side_effect=side_eff):
            res = execute_text_with_failover("sys", "usr")
            assert res["content"] == "Groq reply"
            assert res["provider"] == "groq"
            assert res["model"] == "llama-3.3-70b-versatile"
            assert res["fallback_triggered"] is True
            assert res["primary_error_category"] == "missing_credentials"
            assert calls == {"gemini": 0, "groq": 1}

    @pytest.mark.parametrize(
        "exc_or_code,expected_cat",
        [
            (401, "auth_error"),
            (403, "permission_denied"),
            (429, "rate_limit_or_quota"),
            (503, "server_error"),
            ("timeout", "timeout"),
            ("conn", "connection_error"),
        ],
    )
    def test_eligible_gemini_failures_trigger_groq_failover(self, monkeypatch, exc_or_code, expected_cat):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-secret-1")
        monkeypatch.setattr(Config, "GROQ_API_KEY", "groq-secret-1")
        monkeypatch.setattr(Config, "LLM_FAILOVER_ENABLED", True)

        def _gem_fail(*args, **kwargs):
            if exc_or_code == "timeout":
                raise requests.exceptions.Timeout("timed out")
            if exc_or_code == "conn":
                raise requests.exceptions.ConnectionError("conn err")
            return _mock_http_err(int(exc_or_code))

        side_eff, calls = _make_router_mock(_gem_fail, _mock_ok("Groq recovered"))
        with patch("requests.post", side_effect=side_eff):
            res = execute_text_with_failover("sys", "usr")
            assert res["content"] == "Groq recovered"
            assert res["provider"] == "groq"
            assert res["fallback_triggered"] is True
            assert res["primary_error_category"] == expected_cat
            expected_gem_calls = 2 if expected_cat in ("server_error", "timeout", "connection_error") else 1
            assert calls == {"gemini": expected_gem_calls, "groq": 1}

    def test_invalid_request_400_does_not_failover(self, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-secret-1")
        monkeypatch.setattr(Config, "GROQ_API_KEY", "groq-secret-1")
        monkeypatch.setattr(Config, "LLM_FAILOVER_ENABLED", True)

        side_eff, calls = _make_router_mock(lambda *a, **k: _mock_http_err(400))
        with patch("requests.post", side_effect=side_eff):
            with pytest.raises(ProviderCallError) as exc_info:
                execute_text_with_failover("sys", "usr")
            assert exc_info.value.category == "invalid_request"
            assert calls == {"gemini": 1, "groq": 0}

    def test_both_providers_fail_redacts_all_secrets(self, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-secret-abc")
        monkeypatch.setattr(Config, "GROQ_API_KEY", "groq-secret-xyz")
        monkeypatch.setattr(Config, "LLM_FAILOVER_ENABLED", True)

        def _groq_boom(*a, **k):
            raise RuntimeError("Bearer groq-secret-xyz boom")

        side_eff, _ = _make_router_mock(lambda *a, **k: _mock_http_err(429), _groq_boom)
        with patch("requests.post", side_effect=side_eff):
            with pytest.raises(ProviderCallError) as exc_info:
                execute_text_with_failover("sys", "usr")
            msg = str(exc_info.value)
            assert "gem-secret-abc" not in msg
            assert "groq-secret-xyz" not in msg

    def test_structured_json_failover_and_validation(self, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-secret-1")
        monkeypatch.setattr(Config, "GROQ_API_KEY", "groq-secret-1")
        monkeypatch.setattr(Config, "LLM_FAILOVER_ENABLED", True)

        side_ok, calls_ok = _make_router_mock(_mock_ok('{"k": 1}'))
        with patch("requests.post", side_effect=side_ok):
            ok = execute_json_with_failover("sys", "usr", required_keys=("k",))
            assert ok["data"] == {"k": 1}
            assert ok["provider"] == "gemini"
            assert calls_ok == {"gemini": 1, "groq": 0}

        side_fb, calls_fb = _make_router_mock(lambda *a, **k: _mock_http_err(503), _mock_ok('{"k": 2}'))
        with patch("requests.post", side_effect=side_fb):
            fb = execute_json_with_failover("sys", "usr", required_keys=("k",))
            assert fb["data"] == {"k": 2}
            assert fb["provider"] == "groq"
            assert fb["fallback_triggered"] is True
            assert calls_fb == {"gemini": 2, "groq": 1}

        side_bad, _ = _make_router_mock(lambda *a, **k: _mock_http_err(503), _mock_ok("not-json"))
        with patch("requests.post", side_effect=side_bad):
            with pytest.raises(ProviderCallError) as exc_info:
                execute_json_with_failover("sys", "usr", required_keys=("k",))
            assert exc_info.value.category == "malformed_response"


class TestVisionFailover:
    def test_gemini_vision_success_and_groq_failover(self, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-secret-1")
        monkeypatch.setattr(Config, "GROQ_API_KEY", "groq-secret-1")
        monkeypatch.setattr(Config, "GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
        monkeypatch.setattr(Config, "LLM_FAILOVER_ENABLED", True)
        png = _make_png("ARCH")

        side_ok, calls_ok = _make_router_mock(_mock_ok(_valid_vision_payload()))
        with patch("requests.post", side_effect=side_ok):
            res = analyze_image_visuals_routed("arch.png", png)
            assert res["success"] is True
            assert res["provider"] == "gemini"
            assert res["fallback_triggered"] is False
            assert calls_ok == {"gemini": 1, "groq": 0}

        side_fb, calls_fb = _make_router_mock(
            lambda *a, **k: _mock_http_err(429),
            _mock_ok(_valid_vision_payload()),
        )
        with patch("requests.post", side_effect=side_fb):
            res_fb = analyze_image_visuals_routed("arch.png", png)
            assert res_fb["success"] is True
            assert res_fb["provider"] == "groq"
            assert res_fb["model"] == "qwen/qwen3.8-27b"
            assert res_fb["fallback_triggered"] is True
            assert res_fb["primary_error_category"] == "rate_limit_or_quota"
            assert calls_fb == {"gemini": 1, "groq": 1}

    def test_corrupt_image_rejected_locally_and_ocr_preserved_when_both_fail(self, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-secret-1")
        monkeypatch.setattr(Config, "GROQ_API_KEY", "groq-secret-1")

        side_none, calls_none = _make_router_mock(None, None)
        with patch("requests.post", side_effect=side_none):
            bad = analyze_image_visuals_routed("bad.png", b"not-an-image")
            assert bad["success"] is False
            assert bad["error_category"] == "invalid_image"
            assert calls_none == {"gemini": 0, "groq": 0}

        png = _make_png("OCR TEXT")
        side_fail, calls_fail = _make_router_mock(
            lambda *a, **k: _mock_http_err(503),
            lambda *a, **k: _mock_http_err(503),
        )
        with patch(
            "src.ingestion.ingestion_pipeline.extract_image_text",
            return_value={
                "success": True,
                "extracted_text": "OCR TEXT",
                "content_units": [{"text": "OCR TEXT", "metadata": {}}],
                "warnings": [],
                "error": None,
            },
        ), patch("requests.post", side_effect=side_fail):
            res = ingest_file("ocr.png", png, enable_vision=True, vision_provider="auto")
            assert res["success"] is True
            assert res["metadata"]["ocr_success"] is True
            assert res["metadata"]["vision_success"] is False
            assert "OCR TEXT" in res["extracted_text"]
            assert calls_fail == {"gemini": 2, "groq": 1}


class TestFastAPIChatAndHealthFailoverIntegration:
    def test_health_and_chat_failover_without_duplicate_messages(self, tmp_path, monkeypatch):
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(Config, "APP_PROFILE", "local")
        monkeypatch.setattr(Config, "DATA_DIR", data_dir)
        monkeypatch.setattr(Config, "UPLOAD_DIR", data_dir / "uploads")
        monkeypatch.setattr(Config, "DOCUMENT_VERSIONS_DIR", data_dir / "document_versions")
        monkeypatch.setattr(Config, "CHROMA_PERSIST_DIR", data_dir / "vector_store")
        monkeypatch.setattr(Config, "CHROMA_COLLECTION_NAME", "test_failover_kb")
        monkeypatch.setattr(Config, "VISUAL_ANALYSIS_DIR", data_dir / "visual_analysis")
        monkeypatch.setattr(Config, "LEXICAL_INDEX_DIR", data_dir / "lexical_index")
        monkeypatch.setattr(Config, "LIBRARY_MANIFEST_PATH", data_dir / "library_manifest.json")
        monkeypatch.setattr(Config, "WORKSPACE_MANIFEST_PATH", data_dir / "workspace_manifest.json")
        monkeypatch.setattr(Config, "CONVERSATIONS_DIR", data_dir / "conversations")
        monkeypatch.setattr(Config, "GRAPH_DB_PATH", data_dir / "knowledge_graph" / "graph.db")
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-secret-key")
        monkeypatch.setattr(Config, "GROQ_API_KEY", "groq-secret-key")
        monkeypatch.setattr(Config, "GROQ_TEXT_MODEL", "llama-3.3-70b-versatile")
        monkeypatch.setattr(Config, "LLM_FAILOVER_ENABLED", True)
        monkeypatch.setattr(Config, "RERANKER_ENABLED", False)
        monkeypatch.setattr(Config, "GRAPH_RETRIEVAL_ENABLED", False)
        monkeypatch.setattr(Config, "AGENTIC_RAG_ENABLED", False)

        embedder = EmbeddingService()
        app = create_app()
        app.dependency_overrides[get_embedding_service] = lambda: embedder

        with TestClient(app) as client:
            h = client.get("/api/health")
            assert h.status_code == 200
            hj = h.json()
            assert hj["gemini_configured"] is True
            assert hj["groq_configured"] is True
            assert hj["primary_provider"] == "gemini"
            assert hj["fallback_provider"] == "groq"
            assert hj["failover_enabled"] is True
            assert hj["usable_provider_available"] is True
            assert "gem-secret-key" not in h.text
            assert "groq-secret-key" not in h.text

            ws_id = client.post("/api/workspaces", json={"name": "FailoverWS"}).json()["workspace"]["workspace_id"]
            up = client.post(
                "/api/documents/upload",
                files=[("files", ("java.txt", b"Java Streams process collections declaratively.", "text/plain"))],
                data={"workspace_id": ws_id},
            )
            assert up.status_code == 200

            side_chat, calls_chat = _make_router_mock(
                lambda *a, **k: _mock_http_err(429),
                _mock_ok("Java Streams process collections declaratively [C1]."),
            )
            with patch("requests.post", side_effect=side_chat):
                chat_r = client.post("/api/chat/ask", json={"question": "What do Java Streams do?", "workspace_id": ws_id})
                assert chat_r.status_code == 200
                cj = chat_r.json()
                assert cj["success"] is True
                assert cj["answer_mode"] == "llm_generated"
                assert cj["diagnostics"]["provider"] == "groq"
                assert cj["diagnostics"]["model"] == "llama-3.3-70b-versatile"
                assert cj["diagnostics"]["fallback_triggered"] is True
                assert cj["diagnostics"]["primary_error_category"] == "rate_limit_or_quota"
                assert "gem-secret-key" not in chat_r.text
                assert "groq-secret-key" not in chat_r.text
                assert calls_chat == {"gemini": 1, "groq": 1}

                conv = get_conversation(cj["conversation_id"], conversations_dir=data_dir / "conversations")
                assert len(conv["messages"]) == 2
                assert [m["role"] for m in conv["messages"]] == ["user", "assistant"]
