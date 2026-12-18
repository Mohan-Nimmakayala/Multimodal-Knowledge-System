from __future__ import annotations

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.api.dependencies.runtime import get_embedding_service
from backend.api.main import create_app
from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.qa.answer_generator import AnswerGenerator, INSUFFICIENT_EVIDENCE_MESSAGE


def _mock_ok(text: str) -> MagicMock:
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"choices": [{"message": {"content": text}}]}
    return resp


def _mock_429() -> MagicMock:
    import requests

    resp = MagicMock()
    resp.status_code = 429
    resp.raise_for_status.side_effect = requests.HTTPError("429", response=resp)
    return resp


def _setup_app(tmp_path, monkeypatch, embedder):
    data_dir = tmp_path / "data"
    monkeypatch.setattr(Config, "APP_PROFILE", "local")
    monkeypatch.setattr(Config, "DATA_DIR", data_dir)
    monkeypatch.setattr(Config, "UPLOAD_DIR", data_dir / "uploads")
    monkeypatch.setattr(Config, "DOCUMENT_VERSIONS_DIR", data_dir / "document_versions")
    monkeypatch.setattr(Config, "CHROMA_PERSIST_DIR", data_dir / "vector_store")
    monkeypatch.setattr(Config, "CHROMA_COLLECTION_NAME", "style_test_kb")
    monkeypatch.setattr(Config, "VISUAL_ANALYSIS_DIR", data_dir / "visual_analysis")
    monkeypatch.setattr(Config, "LEXICAL_INDEX_DIR", data_dir / "lexical_index")
    monkeypatch.setattr(Config, "LIBRARY_MANIFEST_PATH", data_dir / "library_manifest.json")
    monkeypatch.setattr(Config, "WORKSPACE_MANIFEST_PATH", data_dir / "workspace_manifest.json")
    monkeypatch.setattr(Config, "CONVERSATIONS_DIR", data_dir / "conversations")
    monkeypatch.setattr(Config, "GRAPH_DB_PATH", data_dir / "knowledge_graph" / "graph.db")
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setattr(Config, "GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr(Config, "GROQ_API_KEY", "fake-groq-key")
    monkeypatch.setattr(Config, "GROQ_TEXT_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setattr(Config, "LLM_PRIMARY_PROVIDER", "gemini")
    monkeypatch.setattr(Config, "LLM_FALLBACK_PROVIDER", "groq")
    monkeypatch.setattr(Config, "LLM_FAILOVER_ENABLED", True)
    monkeypatch.setattr(Config, "RERANKER_ENABLED", False)
    monkeypatch.setattr(Config, "GRAPH_RETRIEVAL_ENABLED", False)
    monkeypatch.setattr(Config, "AGENTIC_RAG_ENABLED", False)

    app = create_app()
    app.dependency_overrides[get_embedding_service] = lambda: embedder
    return app


def test_style_prompt_differentiation_and_gemini_groq_consistency(tmp_path, monkeypatch):
    embedder = EmbeddingService()
    app = _setup_app(tmp_path, monkeypatch, embedder)

    with TestClient(app) as client:
        ws_id = client.post("/api/workspaces", json={"name": "StyleWS"}).json()["workspace"]["workspace_id"]
        doc_bytes = (
            "Servlets vs JSP (JavaServer Pages):\n"
            "1. Servlets are Java classes extending HttpServlet that process HTTP requests and responses.\n"
            "2. JSP pages are HTML-centric templates with embedded Java compiled into Servlets by the container.\n"
            "3. Servlets handle controller logic; JSP focuses on presentation."
        ).encode("utf-8")
        assert (
            client.post(
                "/api/documents/upload",
                files=[("files", ("servlets_jsp.txt", doc_bytes, "text/plain"))],
                data={"workspace_id": ws_id},
            ).status_code
            == 200
        )

        # Missing preference defaults to balanced; invalid preference rejected with 422
        assert (
            client.post(
                "/api/chat/ask",
                json={"question": "What are the differences between Servlets and JSP?", "answer_style_preference": "poetic", "workspace_id": ws_id},
            ).status_code
            == 422
        )

        captured_prompts: dict[str, str] = {}

        def _style_aware_mock(url, *args, **kwargs):
            payload = kwargs.get("json") or {}
            user_msg = payload["messages"][-1]["content"]
            for pref in ("balanced", "concise", "detailed", "structured"):
                if f"User Style Preference: {pref}" in user_msg:
                    captured_prompts[pref] = user_msg
                    break
            if "STYLE = CONCISE" in user_msg:
                return _mock_ok("Servlets handle controller logic in Java; JSP handles HTML views and compiles into a Servlet [C1].")
            if "STYLE = DETAILED" in user_msg:
                return _mock_ok(
                    "Servlets and JavaServer Pages (JSP) serve complementary roles in Java web applications [C1]. "
                    "A Servlet is a Java class extending HttpServlet that directly processes incoming HTTP requests and generates responses, "
                    "making it well-suited for controller and business logic [C1]. In contrast, JSP is an HTML-centric template "
                    "with embedded Java code that the Servlet container translates and compiles into a Servlet at runtime, "
                    "making it better suited for presentation views [C1]."
                )
            if "STYLE = STRUCTURED" in user_msg:
                return _mock_ok(
                    "### Servlets vs JSP\n\n"
                    "| Aspect | Servlets | JSP |\n|---|---|---|\n"
                    "| Type | Java class (`HttpServlet`) | HTML-centric template |\n"
                    "| Role | Controller & request processing | Presentation view |\n\n"
                    "The Servlet container compiles JSP into a Servlet [C1]."
                )
            return _mock_ok(
                "Servlets are Java classes that process HTTP requests and controller logic, whereas JSP pages are HTML-centric templates "
                "that the container compiles into Servlets for presentation views [C1]."
            )

        # Same-question comparison across all 4 styles
        comparison_results = {}
        question = "What are the differences between Servlets and JSP?"
        with patch("requests.post", side_effect=_style_aware_mock):
            for pref in ("balanced", "concise", "detailed", "structured"):
                r = client.post(
                    "/api/chat/ask",
                    json={"question": question, "workspace_id": ws_id, "answer_style_preference": pref},
                )
                assert r.status_code == 200
                body = r.json()
                assert body["answer_mode"] == "llm_generated"
                assert body["diagnostics"]["answer_style_preference"] == pref
                assert len(body["citations"]) == 1
                comparison_results[pref] = {
                    "word_count": len(body["answer"].split()),
                    "answer": body["answer"],
                }

        # Verify prompt instructions are distinct and non-contradictory
        assert "STYLE = BALANCED:" in captured_prompts["balanced"]
        assert "STYLE = CONCISE:" in captured_prompts["concise"]
        assert "STYLE = DETAILED:" in captured_prompts["detailed"]
        assert "STYLE = STRUCTURED:" in captured_prompts["structured"]
        assert len(set(captured_prompts.values())) == 4
        assert comparison_results["concise"]["word_count"] < comparison_results["balanced"]["word_count"]
        assert comparison_results["detailed"]["word_count"] > comparison_results["balanced"]["word_count"]
        assert "### " in comparison_results["structured"]["answer"]

        # Verify Groq fallback receives the EXACT SAME style instructions when Gemini fails
        groq_prompts: list[str] = []

        def _gemini_429_groq_ok(url, *args, **kwargs):
            if "generativelanguage.googleapis.com" in url:
                return _mock_429()
            groq_prompts.append((kwargs.get("json") or {})["messages"][-1]["content"])
            return _mock_ok("Groq concise answer [C1].")

        with patch("requests.post", side_effect=_gemini_429_groq_ok):
            r_fb = client.post(
                "/api/chat/ask",
                json={"question": question, "workspace_id": ws_id, "answer_style_preference": "concise"},
            )
        assert r_fb.status_code == 200
        assert r_fb.json()["diagnostics"]["fallback_triggered"] is True
        assert r_fb.json()["diagnostics"]["provider"] == "groq"
        assert "STYLE = CONCISE:" in groq_prompts[0]
        assert "User Style Preference: concise" in groq_prompts[0]

        # Verify insufficient_evidence abstention is preserved regardless of style
        r_insuf = client.post(
            "/api/chat/ask",
            json={"question": "How do you bake sourdough bread?", "workspace_id": ws_id, "answer_style_preference": "detailed"},
        )
        assert r_insuf.status_code == 200
        assert r_insuf.json()["answer_mode"] == "insufficient_evidence"
        assert r_insuf.json()["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE
