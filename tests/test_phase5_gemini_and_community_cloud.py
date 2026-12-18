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
