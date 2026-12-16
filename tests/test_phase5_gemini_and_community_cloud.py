from __future__ import annotations

import importlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from config import Config
from src.qa.answer_generator import (
    AnswerGenerator,
    _call_openai_compatible,
    _sanitize_http_error,
)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GEMINI_ENDPOINT = f"{GEMINI_BASE_URL}/chat/completions"
DUMMY_KEY = "test-placeholder-key-not-real"


def _make_chunk(
    text: str = "Vector databases store embeddings for semantic similarity search.",
    file_name: str = "sample_guide.docx",
    file_id: str = "doc-guide-1",
    page_number: int | None = 1,
    chunk_id: str = "doc-guide-1_chunk_0",
) -> dict:
    return {
        "chunk_id": chunk_id,
        "content": text,
        "file_id": file_id,
        "file_name": file_name,
        "file_type": "docx",
        "page_number": page_number,
        "chunk_index": 0,
        "source_type": "text",
        "distance": 0.15,
        "similarity": 0.85,
        "score": 0.85,
    }


def _mock_response(status_code: int = 200, payload: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload or {}
    if status_code >= 400:
        err = requests.exceptions.HTTPError(f"{status_code} Error", response=resp)
        resp.raise_for_status.side_effect = err
    else:
        resp.raise_for_status.return_value = None
    return resp


class TestGeminiOpenAICompatible:
    def test_gemini_endpoint_auth_and_omits_temperature(self, monkeypatch):
        captured = {}

        def fake_post(url, headers=None, json=None, timeout=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            captured["timeout"] = timeout
            return _mock_response(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": json_lib.dumps(
                                    {
                                        "status": "answered",
                                        "answer": "Embeddings enable semantic similarity search [S1].",
                                        "cited_sources": ["S1"],
                                        "answer_format": "explanatory",
                                    }
                                )
                            }
                        }
                    ]
                },
            )

        json_lib = json
        monkeypatch.setattr(requests, "post", fake_post)

        raw = _call_openai_compatible(
            question="What do vector databases store?",
            context="[S1] sample_guide.docx (page 1): Vector databases store embeddings.",
            provider="openai_compatible",
            api_key=DUMMY_KEY,
            model="gemini-3.6-flash",
            base_url=GEMINI_BASE_URL,
            timeout=90,
        )

        assert captured["url"] == GEMINI_ENDPOINT
        assert captured["headers"]["Authorization"] == f"Bearer {DUMMY_KEY}"
        assert captured["headers"]["Content-Type"] == "application/json"
        assert captured["json"]["model"] == "gemini-3.6-flash"
        assert "temperature" not in captured["json"]
        assert captured["timeout"] == 90
        assert "Embeddings enable semantic similarity search [S1]." in raw

    def test_other_openai_compatible_models_retain_temperature(self, monkeypatch):
        captured = {}

        def fake_post(url, headers=None, json=None, timeout=None):
            captured["json"] = json
            return _mock_response(
                200,
                {"choices": [{"message": {"content": "ok"}}]},
            )

        monkeypatch.setattr(requests, "post", fake_post)

        _call_openai_compatible(
            question="Hello?",
            context="[S1] doc.txt: hello",
            provider="openai_compatible",
            api_key=DUMMY_KEY,
            model="gpt-4o-mini",
            base_url="https://api.openai.com/v1",
            timeout=30,
        )

        assert captured["json"]["temperature"] == 0.0

    @pytest.mark.parametrize("status_code", [400, 401, 403, 404, 429, 500, 503])
    def test_http_errors_sanitized_and_never_leak_key(self, monkeypatch, status_code):
        def fake_post(url, headers=None, json=None, timeout=None):
            return _mock_response(status_code)

        monkeypatch.setattr(requests, "post", fake_post)
        monkeypatch.setattr(Config, "LLM_PROVIDER", "openai_compatible")
        monkeypatch.setattr(Config, "LLM_API_KEY", DUMMY_KEY)
        monkeypatch.setattr(Config, "LLM_MODEL", "gemini-3.6-flash")
        monkeypatch.setattr(Config, "LLM_BASE_URL", GEMINI_BASE_URL)
        monkeypatch.setattr(Config, "LLM_TIMEOUT_SECONDS", 90)

        gen = AnswerGenerator()
        result = gen.generate_answer("What do vector databases store?", [_make_chunk()])

        assert result["answer_mode"] == "retrieval_fallback"
        assert len(result["citations"]) == 1
        joined_warnings = " ".join(result["warnings"])
        assert DUMMY_KEY not in joined_warnings
        assert DUMMY_KEY not in result["answer"]
        assert _sanitize_http_error(status_code) in joined_warnings

    def test_timeout_falls_back_cleanly_without_leaking_key(self, monkeypatch):
        def fake_post(url, headers=None, json=None, timeout=None):
            raise requests.exceptions.Timeout(f"Timed out with Bearer {DUMMY_KEY}")

        monkeypatch.setattr(requests, "post", fake_post)
        monkeypatch.setattr(Config, "LLM_PROVIDER", "openai_compatible")
        monkeypatch.setattr(Config, "LLM_API_KEY", DUMMY_KEY)
        monkeypatch.setattr(Config, "LLM_MODEL", "gemini-3.6-flash")
        monkeypatch.setattr(Config, "LLM_BASE_URL", GEMINI_BASE_URL)
        monkeypatch.setattr(Config, "LLM_TIMEOUT_SECONDS", 90)

        gen = AnswerGenerator()
        result = gen.generate_answer("What do vector databases store?", [_make_chunk()])

        assert result["answer_mode"] == "retrieval_fallback"
        assert len(result["citations"]) == 1
        assert DUMMY_KEY not in " ".join(result["warnings"])
        assert "timed out" in " ".join(result["warnings"]).lower()

    def test_empty_response_falls_back_with_citations(self, monkeypatch):
        monkeypatch.setattr(
            requests,
            "post",
            lambda *a, **kw: _mock_response(200, {"choices": [{"message": {"content": ""}}]}),
        )
        monkeypatch.setattr(Config, "LLM_PROVIDER", "openai_compatible")
        monkeypatch.setattr(Config, "LLM_API_KEY", DUMMY_KEY)
        monkeypatch.setattr(Config, "LLM_MODEL", "gemini-3.6-flash")
        monkeypatch.setattr(Config, "LLM_BASE_URL", GEMINI_BASE_URL)

        gen = AnswerGenerator()
        result = gen.generate_answer("What do vector databases store?", [_make_chunk()])

        assert result["answer_mode"] == "retrieval_fallback"
        assert len(result["citations"]) == 1

    def test_invalid_citation_rejected_and_falls_back(self, monkeypatch):
        payload = {
            "choices": [
                {
                    "message": {
                        "content": "Supported fact [C99]."
                    }
                }
            ]
        }
        monkeypatch.setattr(requests, "post", lambda *a, **kw: _mock_response(200, payload))
        monkeypatch.setattr(Config, "LLM_PROVIDER", "openai_compatible")
        monkeypatch.setattr(Config, "LLM_API_KEY", DUMMY_KEY)
        monkeypatch.setattr(Config, "LLM_MODEL", "gemini-3.6-flash")
        monkeypatch.setattr(Config, "LLM_BASE_URL", GEMINI_BASE_URL)

        gen = AnswerGenerator()
        result = gen.generate_answer("What do vector databases store?", [_make_chunk()])

        assert result["answer_mode"] == "insufficient_evidence"
        assert result["success"] is False
        assert "invalid citation markers" in result["answer"].lower()

    def test_insufficient_evidence_abstention(self, monkeypatch):
        payload = {
            "choices": [
                {
                    "message": {
                        "content": "INSUFFICIENT_EVIDENCE: Not covered in retrieved sources."
                    }
                }
            ]
        }
        monkeypatch.setattr(requests, "post", lambda *a, **kw: _mock_response(200, payload))
        monkeypatch.setattr(Config, "LLM_PROVIDER", "openai_compatible")
        monkeypatch.setattr(Config, "LLM_API_KEY", DUMMY_KEY)
        monkeypatch.setattr(Config, "LLM_MODEL", "gemini-3.6-flash")
        monkeypatch.setattr(Config, "LLM_BASE_URL", GEMINI_BASE_URL)

        gen = AnswerGenerator()
        result = gen.generate_answer("What is the company stock price?", [_make_chunk()])

        assert result["answer_mode"] == "insufficient_evidence"
        assert result["evidence_sufficient"] is False
        assert "not covered" in result["answer"].lower() or "insufficient" in result["answer"].lower()


class TestCommunityCloudProfileAndUI:
    def test_configure_runtime_profile_local_default_unchanged(self, monkeypatch):
        import streamlit as st
        import sys

        frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
        if str(frontend_dir) not in sys.path:
            sys.path.insert(0, str(frontend_dir))

        monkeypatch.delenv("APP_PROFILE", raising=False)
        monkeypatch.setattr(st, "secrets", {})
        import app as frontend_app

        warning = frontend_app._configure_runtime_profile_from_secrets()
        assert warning is None
        assert Config.APP_PROFILE == "local"

    def test_configure_runtime_profile_community_cloud_sets_env_and_warns_without_key(self, monkeypatch):
        import os
        import sys
        import streamlit as st

        frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
        if str(frontend_dir) not in sys.path:
            sys.path.insert(0, str(frontend_dir))

        monkeypatch.setenv("APP_PROFILE", "community_cloud")
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        monkeypatch.setattr(st, "secrets", {"APP_PROFILE": "community_cloud"})

        import app as frontend_app

        warning = frontend_app._configure_runtime_profile_from_secrets()
        assert warning is not None
        assert "GEMINI_API_KEY" in warning
        assert os.environ["LLM_PROVIDER"] == "openai_compatible"
        assert os.environ["LLM_BASE_URL"] == GEMINI_BASE_URL
        assert os.environ["LLM_MODEL"] == "gemini-3.6-flash"
        assert os.environ["ENABLE_IMAGE_VISION"] == "false"

        # With GEMINI_API_KEY provided, warning disappears and LLM_API_KEY is populated
        monkeypatch.setattr(
            st,
            "secrets",
            {"APP_PROFILE": "community_cloud", "GEMINI_API_KEY": DUMMY_KEY},
        )
        warning_with_key = frontend_app._configure_runtime_profile_from_secrets()
        assert warning_with_key is None
        assert os.environ["LLM_API_KEY"] == DUMMY_KEY

        # Verify fresh Config import picks up APP_PROFILE=community_cloud in a clean process
        import subprocess

        backend_dir = Path(__file__).resolve().parent.parent / "backend"
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "from config import Config; assert Config.APP_PROFILE == 'community_cloud'",
            ],
            env={**os.environ, "PYTHONPATH": str(backend_dir)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    def test_community_cloud_app_test_seeds_sample_corpus_and_enforces_readonly_ui(
        self, monkeypatch, tmp_path
    ):
        from streamlit.testing.v1 import AppTest

        cloud_data = tmp_path / "cloud_data"
        monkeypatch.setenv("APP_PROFILE", "community_cloud")
        monkeypatch.setenv("APP_DATA_DIR", str(cloud_data))
        monkeypatch.setattr(Config, "APP_PROFILE", "community_cloud")
        monkeypatch.setattr(Config, "DATA_DIR", cloud_data)
        monkeypatch.setattr(Config, "UPLOAD_DIR", cloud_data / "uploads")
        monkeypatch.setattr(Config, "CHROMA_PERSIST_DIR", cloud_data / "vector_store")
        monkeypatch.setattr(Config, "LEXICAL_INDEX_DIR", cloud_data / "lexical_index")
        monkeypatch.setattr(Config, "CONVERSATIONS_DIR", cloud_data / "conversations")
        monkeypatch.setattr(Config, "WORKSPACE_MANIFEST_PATH", cloud_data / "workspace_manifest.json")
        monkeypatch.setattr(Config, "LIBRARY_MANIFEST_PATH", cloud_data / "library_manifest.json")
        monkeypatch.setattr(Config, "GRAPH_DB_PATH", cloud_data / "knowledge_graph" / "graph.db")
        monkeypatch.setattr(Config, "ANALYTICS_DB_PATH", cloud_data / "analytics" / "analytics.db")
        monkeypatch.setattr(Config, "RERANKER_ENABLED", False)
        monkeypatch.setattr(Config, "ENABLE_IMAGE_VISION", False)
        monkeypatch.setattr(Config, "CONVERSATION_PERSISTENCE_ENABLED", False)

        app_path = Path(__file__).resolve().parent.parent / "frontend" / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=60)
        at.secrets["APP_PROFILE"] = "community_cloud"
        at.secrets["GEMINI_API_KEY"] = DUMMY_KEY
        at.run()

        assert not at.exception
        # Sidebar should not show persistent Recent Chats in community_cloud mode
        sidebar_markdown = " ".join(m.value for m in at.sidebar.markdown)
        assert "Recent Chats" not in sidebar_markdown

        # Sample corpus should have been seeded into temporary ChromaDB
        from src.indexing.vector_store import VectorStore

        store = VectorStore()
        assert store.count() > 0

        # Switch to Knowledge Library view and verify read-only mode
        lib_btns = [b for b in at.sidebar.button if "Knowledge Library" in b.label]
        assert lib_btns
        lib_btns[0].click().run()
        assert not at.exception
        info_texts = " ".join(i.value for i in at.info)
        assert "read-only" in info_texts.lower()
        btn_labels = [b.label for b in at.button]
        assert not any("Clear Entire Library" in lbl for lbl in btn_labels)
        assert not any(lbl == "Remove" for lbl in btn_labels)
