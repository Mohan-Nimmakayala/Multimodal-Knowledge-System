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

        assert result["answer_mode"] == "generation_unavailable"
        assert result["success"] is False
        assert result["evidence_sufficient"] is False
        assert "Vector databases store embeddings" not in result["answer"]
        assert result["provider_error_category"] in (
            "invalid_request",
            "auth_error",
            "permission_denied",
            "not_found",
            "rate_limit_or_quota",
            "server_error",
        )
        assert len(result["citations"]) == 1
        joined_warnings = " ".join(result["warnings"])
        assert DUMMY_KEY not in joined_warnings
        assert DUMMY_KEY not in result["answer"]
        assert DUMMY_KEY not in (result.get("error") or "")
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

        assert result["answer_mode"] == "generation_unavailable"
        assert result["success"] is False
        assert result["provider_error_category"] == "timeout"
        assert "Vector databases store embeddings" not in result["answer"]
        assert len(result["citations"]) == 1
        assert DUMMY_KEY not in " ".join(result["warnings"])
        assert "timed out" in " ".join(result["warnings"]).lower()

    def test_connection_failure_distinguished_without_leaking_key(self, monkeypatch):
        def fake_post(url, headers=None, json=None, timeout=None):
            raise requests.exceptions.ConnectionError(f"DNS failure for Bearer {DUMMY_KEY}")

        monkeypatch.setattr(requests, "post", fake_post)
        monkeypatch.setattr(Config, "LLM_PROVIDER", "openai_compatible")
        monkeypatch.setattr(Config, "LLM_API_KEY", DUMMY_KEY)
        monkeypatch.setattr(Config, "LLM_MODEL", "gemini-3.6-flash")
        monkeypatch.setattr(Config, "LLM_BASE_URL", GEMINI_BASE_URL)

        gen = AnswerGenerator()
        result = gen.generate_answer("What do vector databases store?", [_make_chunk()])

        assert result["answer_mode"] == "generation_unavailable"
        assert result["success"] is False
        assert result["provider_error_category"] == "connection_error"
        assert DUMMY_KEY not in (result.get("error") or "")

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

        assert result["answer_mode"] == "generation_unavailable"
        assert result["success"] is False
        assert result["provider_error_category"] == "malformed_response"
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

        assert result["answer_mode"] == "generation_unavailable"
        assert result["success"] is False
        assert result["provider_error_category"] == "invalid_citations"
        assert "invalid citation markers" in (result.get("error") or "").lower()

    def test_missing_citation_rejected_safely(self, monkeypatch):
        payload = {
            "choices": [
                {
                    "message": {
                        "content": "Vector databases store embeddings without citing any source."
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

        assert result["answer_mode"] == "generation_unavailable"
        assert result["success"] is False
        assert result["provider_error_category"] == "missing_citations"

    @pytest.mark.parametrize("style_pref", ["concise", "detailed", "structured"])
    def test_answer_style_preference_included_in_gemini_prompt(self, monkeypatch, style_pref):
        captured = {}

        def fake_post(url, headers=None, json=None, timeout=None):
            captured["json"] = json
            return _mock_response(
                200,
                {"choices": [{"message": {"content": "Vector databases store embeddings [C1]."}}]},
            )

        monkeypatch.setattr(requests, "post", fake_post)
        monkeypatch.setattr(Config, "LLM_PROVIDER", "openai_compatible")
        monkeypatch.setattr(Config, "LLM_API_KEY", DUMMY_KEY)
        monkeypatch.setattr(Config, "LLM_MODEL", "gemini-3.6-flash")
        monkeypatch.setattr(Config, "LLM_BASE_URL", GEMINI_BASE_URL)

        gen = AnswerGenerator()
        res = gen.generate_answer(
            "Explain vector databases.",
            [_make_chunk()],
            answer_style_preference=style_pref,
        )
        assert res["answer_mode"] == "llm_generated"
        user_msg = captured["json"]["messages"][1]["content"]
        assert f"User Style Preference: {style_pref}" in user_msg
        assert "Valid Citation IDs: C1" in user_msg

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
        assert result["citations"] == []
        assert "couldn't find a relevant reference" in result["answer"].lower()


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

        # With GEMINI_API_KEY and GEMINI_MODEL provided, warning disappears and LLM_MODEL/LLM_API_KEY are populated
        monkeypatch.setattr(
            st,
            "secrets",
            {
                "APP_PROFILE": "community_cloud",
                "GEMINI_API_KEY": DUMMY_KEY,
                "GEMINI_MODEL": "gemini-3.6-flash-custom",
            },
        )
        warning_with_key = frontend_app._configure_runtime_profile_from_secrets()
        assert warning_with_key is None
        assert os.environ["LLM_API_KEY"] == DUMMY_KEY
        assert os.environ["LLM_MODEL"] == "gemini-3.6-flash-custom"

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

    def test_community_cloud_app_test_starts_empty_and_isolated(
        self, monkeypatch, tmp_path
    ):
        from streamlit.testing.v1 import AppTest

        cloud_data = tmp_path / "cloud_data"
        # Simulate legacy v1 session directory that must not be read by sessions_v2
        legacy_dir = cloud_data / "sessions" / "legacy_sid" / "vector_store"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        (legacy_dir / "legacy_marker.txt").write_text("old sample data", encoding="utf-8")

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

        # Fresh session must start with zero indexed documents in sessions_v2
        from src.indexing.vector_store import VectorStore

        sid = at.session_state["cloud_session_id"]
        assert sid
        store = VectorStore(
            persist_dir=cloud_data / "sessions_v2" / sid / "vector_store",
            collection_name=f"kb_session_{sid[:16]}",
        )
        assert store.count() == 0

        # Chat composer in community_cloud must allow file attachments
        assert len(at.chat_input) == 1

        # Switch to Knowledge Library view and verify empty state & protection
        lib_btns = [b for b in at.sidebar.button if "Knowledge Library" in b.label]
        assert lib_btns
        lib_btns[0].click().run()
        assert not at.exception
        info_texts = " ".join(i.value for i in at.info)
        assert "empty knowledge library" in info_texts.lower()
        assert "no documents have been added to this session yet" in info_texts.lower()
        assert "bundled sample" not in info_texts.lower()
        btn_labels = [b.label for b in at.button]
        assert not any("Clear Entire Library" in lbl for lbl in btn_labels)
        assert not any(lbl == "Remove" for lbl in btn_labels)

    def test_community_cloud_sessions_are_isolated_for_upload_retrieval_and_preview(
        self, monkeypatch, tmp_path
    ):
        import sys
        from src.indexing.embedding_service import EmbeddingService
        from src.indexing.vector_store import VectorStore
        from src.services.library_service import list_library, upload_and_index_file
        from src.services.question_service import answer_question
        from src.services.source_preview_service import resolve_source_file

        frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
        if str(frontend_dir) not in sys.path:
            sys.path.insert(0, str(frontend_dir))
        import app as frontend_app

        cloud_data = tmp_path / "cloud_sessions_data"
        monkeypatch.setattr(Config, "APP_PROFILE", "community_cloud")
        monkeypatch.setattr(Config, "DATA_DIR", cloud_data)
        monkeypatch.setattr(Config, "LLM_PROVIDER", "")
        monkeypatch.setattr(Config, "LLM_API_KEY", "")
        monkeypatch.setattr(Config, "RERANKER_ENABLED", False)
        monkeypatch.setattr(Config, "QUERY_REFINEMENT_ENABLED", False)
        monkeypatch.setattr(Config, "ENABLE_IMAGE_VISION", False)
        monkeypatch.setattr(Config, "ANALYTICS_ENABLED", False)

        paths_a = frontend_app.get_runtime_storage_paths("session_alpha_11111111", cloud_data)
        paths_b = frontend_app.get_runtime_storage_paths("session_beta_22222222", cloud_data)

        assert paths_a["chroma_persist_dir"] != paths_b["chroma_persist_dir"]
        assert paths_a["chroma_collection_name"] != paths_b["chroma_collection_name"]
        assert paths_a["upload_dir"] != paths_b["upload_dir"]
        assert paths_a["library_manifest_path"] != paths_b["library_manifest_path"]
        assert paths_a["lexical_index_dir"] != paths_b["lexical_index_dir"]

        embedder = EmbeddingService()
        store_a = VectorStore(
            persist_dir=paths_a["chroma_persist_dir"],
            collection_name=paths_a["chroma_collection_name"],
        )
        store_b = VectorStore(
            persist_dir=paths_b["chroma_persist_dir"],
            collection_name=paths_b["chroma_collection_name"],
        )

        # Upload a unique document ONLY into session A
        up_res = upload_and_index_file(
            "alpha_only.txt",
            b"Confidential session alpha token: ALPHA_SECRET_TOKEN_98765.",
            embedding_service=embedder,
            vector_store=store_a,
            upload_dir=paths_a["upload_dir"],
            manifest_path=paths_a["library_manifest_path"],
            visual_analysis_dir=paths_a["visual_analysis_dir"],
            lexical_index_dir=paths_a["lexical_index_dir"],
            workspace_manifest_path=paths_a["workspace_manifest_path"],
        )
        assert up_res["success"] is True
        alpha_fid = up_res["file_id"]

        # Session A lists it; Session B does not
        lib_a = list_library(vector_store=store_a, manifest_path=paths_a["library_manifest_path"])
        lib_b = list_library(vector_store=store_b, manifest_path=paths_b["library_manifest_path"])
        assert any(d["file_name"] == "alpha_only.txt" for d in lib_a["documents"])
        assert not any(d["file_name"] == "alpha_only.txt" for d in lib_b["documents"])

        # Session A retrieves it; Session B cannot retrieve it
        qa_a = answer_question(
            question="What is the ALPHA_SECRET_TOKEN_98765?",
            embedding_service=embedder,
            vector_store=store_a,
            retrieval_mode="hybrid",
            lexical_index_dir=paths_a["lexical_index_dir"],
        )
        assert qa_a["citations"]
        assert any("ALPHA_SECRET_TOKEN_98765" in c.get("snippet", "") or "alpha_only.txt" in c.get("file_name", "") for c in qa_a["citations"])

        qa_b = answer_question(
            question="What is the ALPHA_SECRET_TOKEN_98765?",
            embedding_service=embedder,
            vector_store=store_b,
            retrieval_mode="hybrid",
            lexical_index_dir=paths_b["lexical_index_dir"],
        )
        assert qa_b["citations"] == []

        # Source preview resolves in Session A and is blocked/not found in Session B
        cite_a = qa_a["citations"][0]
        res_a = resolve_source_file(
            cite_a,
            upload_dir=paths_a["upload_dir"],
            manifest_path=paths_a["library_manifest_path"],
            visual_analysis_dir=paths_a["visual_analysis_dir"],
            versions_dir=paths_a["document_versions_dir"],
        )
        assert res_a["success"] is True
        assert Path(res_a["file_path"]).parent == paths_a["upload_dir"].resolve()

        res_b = resolve_source_file(
            {"file_id": alpha_fid, "file_name": "alpha_only.txt"},
            upload_dir=paths_b["upload_dir"],
            manifest_path=paths_b["library_manifest_path"],
            visual_analysis_dir=paths_b["visual_analysis_dir"],
            versions_dir=paths_b["document_versions_dir"],
        )
        assert res_b["success"] is False

    def test_upload_without_question_does_not_submit_empty_query(self):
        app_src = (Path(__file__).resolve().parent.parent / "frontend" / "app.py").read_text(encoding="utf-8")
        # Both local and community_cloud share the multi-file chat_input composer
        assert 'accept_file="multiple"' in app_src
        assert "if user_text:" in app_src
        assert "elif attached_files:\n            st.rerun()" in app_src

    def test_responsive_chat_layout_and_send_button_css(self):
        app_src = (Path(__file__).resolve().parent.parent / "frontend" / "app.py").read_text(encoding="utf-8")
        assert "max-width: 960px" not in app_src
        assert "max-width: min(1280px" not in app_src
        assert '[data-testid="stSidebar"]' not in app_src
        assert "min-width: 270px" not in app_src
        assert '[data-testid="stMainBlockContainer"]' in app_src
        assert '[data-testid="stBottomBlockContainer"]' in app_src
        assert '[data-testid="stBottom"] > div' in app_src
        assert '[data-testid="stChatInput"]' in app_src
        assert '[data-testid="stChatInputSubmitButton"]' in app_src
        assert "max-width: none !important;" in app_src
        assert "overflow-y: auto;" in app_src
        assert "min-height: 0;" in app_src
        assert "padding-bottom: 8.5rem;" in app_src
        assert "@media (max-width: 768px)" in app_src
        assert "align-self: center;" in app_src
        assert "position: absolute" not in app_src
        assert "position: fixed" not in app_src
        assert "_seed_community_cloud_sample_corpus" not in app_src
        assert "cloud_sample_file_ids" not in app_src
        assert "Bundled sample" not in app_src
        assert 'CLOUD_SESSION_NAMESPACE = "sessions_v2"' in app_src

        cloud_doc = (Path(__file__).resolve().parent.parent / "deployment" / "community_cloud.md").read_text(
            encoding="utf-8"
        )
        assert 'GEMINI_MODEL = "gemini-3.6-flash"' in cloud_doc
