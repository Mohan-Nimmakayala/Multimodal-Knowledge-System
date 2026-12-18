from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.api.dependencies.runtime import get_embedding_service
from backend.api.main import create_app
from config import Config, _load_project_env
from src.indexing.embedding_service import EmbeddingService
from src.qa.gemini_client import (
    GeminiCallError,
    call_gemini_json,
    call_gemini_text,
    is_gemini_configured,
)
from src.qa.provider_router import get_provider_status


def _mock_http_response(status_code: int, content: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    if status_code >= 400:
        import requests

        resp.raise_for_status.side_effect = requests.HTTPError(f"{status_code} Error", response=resp)
        resp.json.return_value = {"error": {"message": f"HTTP {status_code}"}}
    else:
        resp.raise_for_status.return_value = None
        resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    return resp


def test_load_project_env_empty_os_var_does_not_mask_dotenv(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=fake-dotenv-gemini-key\nGROQ_API_KEY=fake-dotenv-groq-key\n", encoding="utf-8")

    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "   ")
    _load_project_env(env_file)

    assert os.environ["GEMINI_API_KEY"] == "fake-dotenv-gemini-key"
    assert os.environ["GROQ_API_KEY"] == "fake-dotenv-groq-key"


def test_health_chat_consistency_repeated_requests_and_failover(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    monkeypatch.setattr(Config, "APP_PROFILE", "local")
    monkeypatch.setattr(Config, "DATA_DIR", data_dir)
    monkeypatch.setattr(Config, "UPLOAD_DIR", data_dir / "uploads")
    monkeypatch.setattr(Config, "DOCUMENT_VERSIONS_DIR", data_dir / "document_versions")
    monkeypatch.setattr(Config, "CHROMA_PERSIST_DIR", data_dir / "vector_store")
    monkeypatch.setattr(Config, "CHROMA_COLLECTION_NAME", "cfg_consistency_kb")
    monkeypatch.setattr(Config, "VISUAL_ANALYSIS_DIR", data_dir / "visual_analysis")
    monkeypatch.setattr(Config, "LEXICAL_INDEX_DIR", data_dir / "lexical_index")
    monkeypatch.setattr(Config, "LIBRARY_MANIFEST_PATH", data_dir / "library_manifest.json")
    monkeypatch.setattr(Config, "WORKSPACE_MANIFEST_PATH", data_dir / "workspace_manifest.json")
    monkeypatch.setattr(Config, "CONVERSATIONS_DIR", data_dir / "conversations")
    monkeypatch.setattr(Config, "GRAPH_DB_PATH", data_dir / "knowledge_graph" / "graph.db")
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "fake-gemini-secret-xyz")
    monkeypatch.setattr(Config, "GEMINI_MODEL", "gemini-3.6-flash")
    monkeypatch.setattr(Config, "GROQ_API_KEY", "fake-groq-secret-xyz")
    monkeypatch.setattr(Config, "GROQ_TEXT_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setattr(Config, "LLM_PRIMARY_PROVIDER", "gemini")
    monkeypatch.setattr(Config, "LLM_FALLBACK_PROVIDER", "groq")
    monkeypatch.setattr(Config, "LLM_FAILOVER_ENABLED", True)
    monkeypatch.setattr(Config, "RERANKER_ENABLED", False)
    monkeypatch.setattr(Config, "GRAPH_RETRIEVAL_ENABLED", False)
    monkeypatch.setattr(Config, "AGENTIC_RAG_ENABLED", False)

    assert Config.is_gemini_configured() is True
    assert is_gemini_configured() is True
    assert get_provider_status()["gemini_configured"] is True

    embedder = EmbeddingService()
    app = create_app()
    app.dependency_overrides[get_embedding_service] = lambda: embedder

    with TestClient(app) as client:
        h1 = client.get("/api/health").json()
        assert h1["gemini_configured"] is True
        assert h1["groq_configured"] is True
        assert h1["primary_provider"] == "gemini"
        assert h1["fallback_provider"] == "groq"

        ws_id = client.post("/api/workspaces", json={"name": "TestWS"}).json()["workspace"]["workspace_id"]
        up = client.post(
            "/api/documents/upload",
            files=[("files", ("java.txt", b"Java Generics ensure compile-time type safety.", "text/plain"))],
            data={"workspace_id": ws_id},
        )
        assert up.status_code == 200

        called_urls: list[str] = []

        def _gemini_ok_only(url, *args, **kwargs):
            called_urls.append(url)
            return _mock_http_response(200, "Java Generics provide compile-time type safety [C1].")

        # 1. Consecutive successful Gemini requests never invoke Groq
        with patch("requests.post", side_effect=_gemini_ok_only):
            r1 = client.post("/api/chat/ask", json={"question": "What do Java Generics provide?", "workspace_id": ws_id})
            r2 = client.post("/api/chat/ask", json={"question": "What do Java Generics ensure?", "workspace_id": ws_id})

        for r in (r1, r2):
            assert r.status_code == 200
            body = r.json()
            assert body["answer_mode"] == "llm_generated"
            diag = body["diagnostics"]
            assert diag["request_id"]
            assert diag["primary_provider"] == "gemini"
            assert diag["primary_configured"] is True
            assert diag["provider"] == "gemini"
            assert diag["fallback_triggered"] is False
            assert "fake-gemini-secret-xyz" not in r.text
            assert "fake-groq-secret-xyz" not in r.text
        assert all("generativelanguage.googleapis.com" in u for u in called_urls)

        # 2. Gemini 401 auth_error -> classified as auth_error (not missing_credentials) and triggers Groq fallback
        def _gemini_401_groq_ok(url, *args, **kwargs):
            if "generativelanguage.googleapis.com" in url:
                return _mock_http_response(401)
            return _mock_http_response(200, "Generics ensure type safety at compile time [C1].")

        with patch("requests.post", side_effect=_gemini_401_groq_ok):
            r3 = client.post("/api/chat/ask", json={"question": "What do Java Generics ensure?", "workspace_id": ws_id})
        d3 = r3.json()["diagnostics"]
        assert d3["primary_error_category"] == "auth_error"
        assert d3["fallback_triggered"] is True
        assert d3["provider"] == "groq"

        # 3. Gemini 429 + Groq 429 -> controlled failure, does NOT mutate Config.is_gemini_configured()
        def _both_429(url, *args, **kwargs):
            return _mock_http_response(429)

        with patch("requests.post", side_effect=_both_429):
            r4 = client.post("/api/chat/ask", json={"question": "What do Java Generics ensure?", "workspace_id": ws_id})
        b4 = r4.json()
        assert b4["answer_mode"] == "generation_unavailable"
        assert b4["diagnostics"]["primary_error_category"] == "rate_limit_or_quota"
        assert b4["diagnostics"]["fallback_error_category"] == "rate_limit_or_quota"
        assert b4["diagnostics"]["fallback_triggered"] is True
        assert Config.is_gemini_configured() is True
        assert client.get("/api/health").json()["gemini_configured"] is True

        # 4. Missing Gemini credentials -> triggers Groq fallback
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "")
        with patch("requests.post", side_effect=lambda u, *a, **k: _mock_http_response(200, "Groq fallback answer [C1].")):
            r5 = client.post("/api/chat/ask", json={"question": "What do Java Generics ensure?", "workspace_id": ws_id})
        d5 = r5.json()["diagnostics"]
        assert d5["primary_configured"] is False
        assert d5["primary_error_category"] == "missing_credentials"
        assert d5["fallback_triggered"] is True
        assert d5["provider"] == "groq"


def test_gemini_client_minimal_text_json_and_bounded_transient_retry(monkeypatch):
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setattr(Config, "GEMINI_MODEL", "gemini-3.6-flash")
    monkeypatch.setattr("src.qa.gemini_client.time.sleep", lambda *_: None)

    # 1. Minimal text success
    with patch("src.qa.gemini_client.requests.post", return_value=_mock_http_response(200, "GEMINI_OK")) as m_ok:
        out = call_gemini_text("Be concise.", "Reply with exactly: GEMINI_OK")
        assert out == "GEMINI_OK"
        assert m_ok.call_count == 1
        sent_payload = m_ok.call_args.kwargs["json"]
        assert sent_payload["model"] == "gemini-3.6-flash"
        assert "temperature" not in sent_payload

    # 2. Transient 503 retries once and succeeds on 2nd attempt
    with patch(
        "src.qa.gemini_client.requests.post",
        side_effect=[_mock_http_response(503), _mock_http_response(200, "GEMINI_OK")],
    ) as m_retry_ok:
        assert call_gemini_text("Be concise.", "Reply with exactly: GEMINI_OK", max_retries=1) == "GEMINI_OK"
        assert m_retry_ok.call_count == 2

    # 3. Persistent 503 stops after bounded max_retries=1 (2 total attempts) and raises server_error
    import pytest

    with patch(
        "src.qa.gemini_client.requests.post",
        side_effect=[_mock_http_response(503), _mock_http_response(503), _mock_http_response(200, "UNREACHABLE")],
    ) as m_retry_fail:
        with pytest.raises(GeminiCallError) as exc_503:
            call_gemini_text("Be concise.", "Hi", max_retries=1)
        assert exc_503.value.category == "server_error"
        assert m_retry_fail.call_count == 2

    # 4. Non-transient 400 invalid_request does NOT trigger transient retries
    with patch("src.qa.gemini_client.requests.post", return_value=_mock_http_response(400)) as m_400:
        with pytest.raises(GeminiCallError) as exc_400:
            call_gemini_text("Be concise.", "Hi", max_retries=1)
        assert exc_400.value.category == "invalid_request"
        assert m_400.call_count == 1

    # 5. Gemini JSON request compatibility
    with patch("src.qa.gemini_client.requests.post", return_value=_mock_http_response(200, '{"status": "ok"}')):
        parsed = call_gemini_json("Return JSON.", "Ping")
        assert parsed == {"status": "ok"}
