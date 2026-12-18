from __future__ import annotations

import pathlib
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, Response
from fastapi.testclient import TestClient

from backend.api.dependencies.runtime import RuntimeResourceManager
from backend.api.dependencies.session import get_session_storage
from backend.api.main import create_app
from config import Config
from src.services.session_storage import (
    CLOUD_SESSION_NAMESPACE,
    generate_session_id,
    is_valid_session_id,
    resolve_runtime_storage_paths,
)

DUMMY_SECRET = "test-secret-placeholder-never-expose"


class TestFastAPIHealthAndCORS:
    def test_health_endpoint_ok_and_never_exposes_secrets(self, monkeypatch, tmp_path):
        monkeypatch.setattr(Config, "APP_PROFILE", "local")
        monkeypatch.setattr(Config, "DATA_DIR", tmp_path / "data")
        monkeypatch.setattr(Config, "GEMINI_API_KEY", DUMMY_SECRET)
        monkeypatch.setattr(Config, "LLM_API_KEY", DUMMY_SECRET)
        monkeypatch.setattr(Config, "GROQ_API_KEY", "")

        app = create_app()
        with TestClient(app) as client:
            resp = client.get("/api/health")

        assert resp.status_code == 200
        body = resp.json()
        assert body == {
            "status": "ok",
            "application": "Multimodal Knowledge Assistant",
            "profile": "local",
            "storage_ready": True,
            "gemini_configured": True,
            "groq_configured": False,
            "primary_provider": "gemini",
            "fallback_provider": "groq",
            "failover_enabled": True,
            "usable_provider_available": True,
        }
        assert DUMMY_SECRET not in resp.text
        assert str(tmp_path) not in resp.text

    def test_health_succeeds_when_gemini_key_missing(self, monkeypatch, tmp_path):
        monkeypatch.setattr(Config, "APP_PROFILE", "local")
        monkeypatch.setattr(Config, "DATA_DIR", tmp_path / "data")
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "")
        monkeypatch.setattr(Config, "LLM_API_KEY", "")
        monkeypatch.setattr(Config, "LLM_PROVIDER", "openai_compatible")

        app = create_app()
        with TestClient(app) as client:
            resp = client.get("/api/health")

        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        assert resp.json()["gemini_configured"] is False

    def test_health_degraded_when_storage_unwritable(self, monkeypatch):
        monkeypatch.setattr(Config, "APP_PROFILE", "local")
        monkeypatch.setattr(
            "backend.api.routers.health.check_storage_writable",
            lambda p: (False, "Permission denied"),
        )

        app = create_app()
        with TestClient(app) as client:
            resp = client.get("/api/health")

        assert resp.status_code == 503
        assert resp.json()["status"] == "degraded"
        assert resp.json()["storage_ready"] is False

    def test_cors_allows_vite_origin_and_blocks_unknown_origin(self):
        app = create_app()
        with TestClient(app) as client:
            ok_resp = client.options(
                "/api/health",
                headers={
                    "Origin": "http://localhost:5173",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert ok_resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
            assert ok_resp.headers.get("access-control-allow-credentials") == "true"

            bad_resp = client.options(
                "/api/health",
                headers={
                    "Origin": "https://evil.example.com",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert "access-control-allow-origin" not in bad_resp.headers


class TestRuntimeResourceManager:
    def test_embedding_service_singleton_and_failure_handling(self, monkeypatch):
        created = []

        def fake_ctor():
            inst = MagicMock(name="EmbeddingServiceInstance")
            created.append(inst)
            return inst

        monkeypatch.setattr("backend.api.dependencies.runtime.EmbeddingService", fake_ctor)

        mgr = RuntimeResourceManager()
        first = mgr.get_embedding_service()
        second = mgr.get_embedding_service()
        assert first is second
        assert len(created) == 1

        mgr.shutdown()
        monkeypatch.setattr(
            "backend.api.dependencies.runtime.EmbeddingService",
            lambda: (_ for _ in ()).throw(RuntimeError("model load boom")),
        )
        with pytest.raises(RuntimeError, match="Embedding service initialization failed"):
            mgr.get_embedding_service()


class TestSessionStorageAndIsolation:
    def test_local_profile_resolves_persistent_config_paths(self, monkeypatch, tmp_path):
        monkeypatch.setattr(Config, "APP_PROFILE", "local")
        monkeypatch.setattr(Config, "DATA_DIR", tmp_path / "data")
        monkeypatch.setattr(Config, "CHROMA_PERSIST_DIR", tmp_path / "data" / "vector_store")

        paths = resolve_runtime_storage_paths(profile="local")
        assert paths["session_id"] == ""
        assert paths["session_root"] == tmp_path / "data"
        assert paths["chroma_persist_dir"] == tmp_path / "data" / "vector_store"
        assert paths["chroma_collection_name"] == Config.CHROMA_COLLECTION_NAME

    def test_hosted_profile_isolates_sessions_and_rejects_traversal(self, tmp_path):
        sid_a = generate_session_id()
        sid_b = generate_session_id()
        assert is_valid_session_id(sid_a)
        assert not is_valid_session_id("../etc/passwd")
        assert not is_valid_session_id("short")

        paths_a = resolve_runtime_storage_paths(
            session_id=sid_a, profile="community_cloud", base_data_dir=tmp_path
        )
        paths_b = resolve_runtime_storage_paths(
            session_id=sid_b, profile="community_cloud", base_data_dir=tmp_path
        )
        assert CLOUD_SESSION_NAMESPACE in str(paths_a["session_root"])
        assert paths_a["session_root"] != paths_b["session_root"]
        assert paths_a["chroma_collection_name"] != paths_b["chroma_collection_name"]
        assert paths_a["upload_dir"] != paths_b["upload_dir"]

        # Malformed / traversal session ID must be regenerated safely inside tmp_path
        paths_bad = resolve_runtime_storage_paths(
            session_id="../../escape", profile="community_cloud", base_data_dir=tmp_path
        )
        assert paths_bad["session_root"].is_relative_to(tmp_path.resolve())
        assert paths_bad["session_id"] != "../../escape"

    def test_independent_clients_receive_isolated_httponly_sessions(self, monkeypatch, tmp_path):
        monkeypatch.setattr(Config, "APP_PROFILE", "community_cloud")
        monkeypatch.setattr(Config, "DATA_DIR", tmp_path)
        monkeypatch.setenv("APP_DATA_DIR", str(tmp_path))

        app = create_app()

        @app.get("/api/_test_session")
        def _probe(request_storage=None):
            return {}

        # Wire probe endpoint using get_session_storage dependency directly
        probe_app = FastAPI()

        from fastapi import Depends

        @probe_app.get("/session-probe")
        def session_probe(storage: dict = Depends(get_session_storage)):
            return {
                "session_id": storage["session_id"],
                "collection": storage["chroma_collection_name"],
            }

        with TestClient(probe_app) as c1, TestClient(probe_app) as c2:
            r1 = c1.get("/session-probe")
            r2 = c2.get("/session-probe")
            assert r1.status_code == 200 and r2.status_code == 200
            assert r1.json()["session_id"] != r2.json()["session_id"]
            assert r1.json()["collection"] != r2.json()["collection"]
            assert "httponly" in r1.headers.get("set-cookie", "").lower()

            # Subsequent request from c1 reuses same cookie-backed session
            r1_again = c1.get("/session-probe")
            assert r1_again.json()["session_id"] == r1.json()["session_id"]

            # Tampered cookie is regenerated
            c1.cookies.set(Config.SESSION_COOKIE_NAME, "../../bad-id")
            r1_tampered = c1.get("/session-probe")
            assert r1_tampered.json()["session_id"] != "../../bad-id"
            assert is_valid_session_id(r1_tampered.json()["session_id"])


def test_backend_has_no_streamlit_dependency():
    for py_file in pathlib.Path("backend").rglob("*.py"):
        content = py_file.read_text(encoding="utf-8", errors="ignore").lower()
        assert "import streamlit" not in content
        assert "from streamlit" not in content
