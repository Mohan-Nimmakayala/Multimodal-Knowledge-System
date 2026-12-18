from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests
from fastapi.testclient import TestClient

from backend.api.dependencies.runtime import get_embedding_service
from backend.api.main import create_app
from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.qa.answer_generator import INSUFFICIENT_EVIDENCE_MESSAGE
from src.services.conversation_service import get_conversation
from src.services.workspace_service import create_workspace


@pytest.fixture()
def shared_embedder():
    return EmbeddingService()


@pytest.fixture()
def chat_client(tmp_path, monkeypatch, shared_embedder):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Config, "APP_PROFILE", "local")
    monkeypatch.setattr(Config, "DATA_DIR", data_dir)
    monkeypatch.setattr(Config, "UPLOAD_DIR", data_dir / "uploads")
    monkeypatch.setattr(Config, "DOCUMENT_VERSIONS_DIR", data_dir / "document_versions")
    monkeypatch.setattr(Config, "CHROMA_PERSIST_DIR", data_dir / "vector_store")
    monkeypatch.setattr(Config, "CHROMA_COLLECTION_NAME", "test_chat_kb")
    monkeypatch.setattr(Config, "VISUAL_ANALYSIS_DIR", data_dir / "visual_analysis")
    monkeypatch.setattr(Config, "LEXICAL_INDEX_DIR", data_dir / "lexical_index")
    monkeypatch.setattr(Config, "LIBRARY_MANIFEST_PATH", data_dir / "library_manifest.json")
    monkeypatch.setattr(Config, "WORKSPACE_MANIFEST_PATH", data_dir / "workspace_manifest.json")
    monkeypatch.setattr(Config, "CONVERSATIONS_DIR", data_dir / "conversations")
    monkeypatch.setattr(Config, "GRAPH_DB_PATH", data_dir / "knowledge_graph" / "graph.db")
    monkeypatch.setattr(Config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "secret-gemini-key-12345")
    monkeypatch.setattr(Config, "LLM_API_KEY", "secret-gemini-key-12345")
    monkeypatch.setattr(Config, "GEMINI_MODEL", "gemini-3.6-flash")
    monkeypatch.setattr(Config, "GROQ_API_KEY", "")
    monkeypatch.setattr(Config, "LLM_FAILOVER_ENABLED", False)
    monkeypatch.setattr(Config, "RERANKER_ENABLED", False)
    monkeypatch.setattr(Config, "GRAPH_RETRIEVAL_ENABLED", False)
    monkeypatch.setattr(Config, "AGENTIC_RAG_ENABLED", False)

    app = create_app()
    app.dependency_overrides[get_embedding_service] = lambda: shared_embedder
    with TestClient(app) as client:
        yield client, data_dir


def _upload_txt(
    client: TestClient,
    filename: str,
    content: str,
    workspace_id: str | None = None,
    conversation_id: str | None = None,
):
    data = {}
    if workspace_id:
        data["workspace_id"] = workspace_id
    if conversation_id:
        data["conversation_id"] = conversation_id
    resp = client.post(
        "/api/documents/upload",
        files=[("files", (filename, content.encode("utf-8"), "text/plain"))],
        data=data,
    )
    assert resp.status_code == 200
    assert resp.json()["succeeded"] == 1


def _mock_gemini_ok(answer_text: str):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": answer_text}}]
    }
    return mock_resp


class TestChatEndpointValidation:
    def test_empty_question_and_invalid_preferences_rejected(self, chat_client):
        client, _ = chat_client
        r_empty = client.post("/api/chat/ask", json={"question": "   "})
        assert r_empty.status_code == 422

        r_long = client.post("/api/chat/ask", json={"question": "x" * 4001})
        assert r_long.status_code == 422

        r_style = client.post(
            "/api/chat/ask",
            json={"question": "What is Java?", "answer_style_preference": "poetic"},
        )
        assert r_style.status_code == 422

        r_lang = client.post(
            "/api/chat/ask",
            json={"question": "What is Java?", "response_language": "klingon"},
        )
        assert r_lang.status_code == 422

    def test_invalid_scope_missing_conversation_and_scope_mismatch(self, chat_client):
        client, data_dir = chat_client
        r_no_ws = client.post(
            "/api/chat/ask",
            json={"question": "Hello?", "workspace_id": "ws_missing"},
        )
        assert r_no_ws.status_code == 404

        r_no_conv = client.post(
            "/api/chat/ask",
            json={"question": "Hello?", "conversation_id": "conv_does_not_exist"},
        )
        assert r_no_conv.status_code == 404

        ws1 = create_workspace("Personal", manifest_path=data_dir / "workspace_manifest.json")["workspace"]
        ws2 = create_workspace("Work", manifest_path=data_dir / "workspace_manifest.json")["workspace"]

        c_resp = client.post(
            "/api/conversations",
            json={"workspace_id": ws1["workspace_id"], "title": "Personal Conv"},
        )
        conv_id = c_resp.json()["conversation"]["conversation_id"]

        r_mismatch = client.post(
            "/api/chat/ask",
            json={
                "question": "Hello?",
                "workspace_id": ws2["workspace_id"],
                "conversation_id": conv_id,
            },
        )
        assert r_mismatch.status_code == 409


class TestChatRAGAndGeminiFlow:
    def test_new_and_existing_conversation_grounded_gemini_answer_and_no_ollama(self, chat_client):
        client, data_dir = chat_client
        ws1 = create_workspace("JavaWS", manifest_path=data_dir / "workspace_manifest.json")["workspace"]
        _upload_txt(
            client,
            "java_generics.txt",
            "Java Generics enable types (classes and interfaces) to be parameters when defining classes, "
            "interfaces, and methods. Generics provide stronger type checks at compile time and eliminate casts.",
            workspace_id=ws1["workspace_id"],
        )

        with patch("src.qa.answer_generator.requests.post", return_value=_mock_gemini_ok(
            "Java Generics allow classes, interfaces, and methods to use type parameters for compile-time type safety [C1]."
        )) as mock_post:
            r1 = client.post(
                "/api/chat/ask",
                json={
                    "question": "Explain Generics in Java.",
                    "workspace_id": ws1["workspace_id"],
                    "conversation_id": None,
                    "answer_style_preference": "concise",
                    "response_language": "auto",
                },
            )
            assert r1.status_code == 200
            body1 = r1.json()
            assert body1["success"] is True
            assert body1["answer_mode"] == "llm_generated"
            assert body1["evidence_sufficient"] is True
            assert "[C1]" in body1["answer"]
            assert len(body1["citations"]) == 1
            assert body1["citations"][0]["file_name"] == "java_generics.txt"
            assert body1["conversation_id"].startswith("conv_")
            assert body1["diagnostics"]["provider"] == "gemini"
            assert body1["diagnostics"]["model"] == "gemini-3.6-flash"
            assert body1["diagnostics"]["citation_validation_status"] == "valid"
            assert "secret-gemini-key-12345" not in r1.text

            assert mock_post.call_count == 1
            called_url = mock_post.call_args.args[0]
            assert called_url.startswith("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")

            # Turn 2 in same conversation (workspace derived from canonical conversation!)
            r2 = client.post(
                "/api/chat/ask",
                json={
                    "question": "What benefits do they provide?",
                    "conversation_id": body1["conversation_id"],
                },
            )
            assert r2.status_code == 200
            body2 = r2.json()
            assert body2["conversation_id"] == body1["conversation_id"]

            conv = get_conversation(body1["conversation_id"], conversations_dir=data_dir / "conversations")
            assert conv is not None
            assert len(conv["messages"]) == 4
            assert [m["role"] for m in conv["messages"]] == ["user", "assistant", "user", "assistant"]

    def test_workspace_and_standalone_conversation_isolation(self, chat_client):
        client, data_dir = chat_client
        ws1 = create_workspace("Physics", manifest_path=data_dir / "workspace_manifest.json")["workspace"]
        ws2 = create_workspace("EmptyWS", manifest_path=data_dir / "workspace_manifest.json")["workspace"]
        _upload_txt(
            client,
            "quantum_notes.txt",
            "Quantum entanglement links particles across distance.",
            workspace_id=ws1["workspace_id"],
        )

        # Standalone conversation A uploads its own doc; Standalone B cannot see it
        conv_a = client.post("/api/conversations", json={"title": "Solo A"}).json()["conversation"]["conversation_id"]
        conv_b = client.post("/api/conversations", json={"title": "Solo B"}).json()["conversation"]["conversation_id"]
        _upload_txt(
            client,
            "solo_a.txt",
            "Apollo project launch window is scheduled for Monday morning.",
            conversation_id=conv_a,
        )

        with patch("src.qa.answer_generator.requests.post", return_value=_mock_gemini_ok(
            "The Apollo launch window is Monday morning [C1]."
        )):
            r_solo_a = client.post(
                "/api/chat/ask",
                json={"question": "When is the Apollo project launch window?", "conversation_id": conv_a},
            )
            assert r_solo_a.status_code == 200
            assert r_solo_a.json()["answer_mode"] == "llm_generated"

        with patch("src.qa.answer_generator.requests.post") as mock_post:
            # Solo B cannot see Solo A's doc or WS1's doc
            r_solo_b = client.post(
                "/api/chat/ask",
                json={"question": "When is the Apollo project launch window?", "conversation_id": conv_b},
            )
            assert r_solo_b.status_code == 200
            assert r_solo_b.json()["answer_mode"] == "insufficient_evidence"

            # EmptyWS cannot see Physics doc
            r_ws2 = client.post(
                "/api/chat/ask",
                json={"question": "What is quantum entanglement?", "workspace_id": ws2["workspace_id"]},
            )
            assert r_ws2.status_code == 200
            assert r_ws2.json()["answer_mode"] == "insufficient_evidence"

            # Unrelated question in Physics -> insufficient_evidence
            r_unrel = client.post(
                "/api/chat/ask",
                json={"question": "How do you bake sourdough bread?", "workspace_id": ws1["workspace_id"]},
            )
            assert r_unrel.status_code == 200
            assert r_unrel.json()["answer_mode"] == "insufficient_evidence"
            assert "Quantum entanglement" not in r_unrel.json()["answer"]
            mock_post.assert_not_called()


class TestGeminiFailureModes:
    @pytest.mark.parametrize(
        "scenario,expected_cat",
        [
            ("missing_key", "missing_credentials"),
            ("http_401", "auth_error"),
            ("http_403", "permission_denied"),
            ("http_429", "rate_limit_or_quota"),
            ("http_503", "server_error"),
            ("timeout", "timeout"),
            ("connection_error", "connection_error"),
            ("empty_content", "malformed_response"),
            ("invalid_citation", "invalid_citations"),
            ("missing_citation", "missing_citations"),
        ],
    )
    def test_gemini_errors_return_generation_unavailable_safely(self, chat_client, monkeypatch, scenario, expected_cat):
        client, data_dir = chat_client
        ws = create_workspace("PolicyWS", manifest_path=data_dir / "workspace_manifest.json")["workspace"]
        _upload_txt(
            client,
            "policy.txt",
            "Annual leave policy grants twenty days of paid vacation per year.",
            workspace_id=ws["workspace_id"],
        )

        if scenario == "missing_key":
            monkeypatch.setattr(Config, "GEMINI_API_KEY", "")
            monkeypatch.setattr(Config, "LLM_API_KEY", "")

        def _fake_post(*args, **kwargs):
            if scenario in ("http_401", "http_403", "http_429", "http_503"):
                code = int(scenario.split("_")[1])
                resp = MagicMock()
                resp.status_code = code
                err = requests.exceptions.HTTPError(f"HTTP {code}", response=resp)
                resp.raise_for_status.side_effect = err
                return resp
            if scenario == "timeout":
                raise requests.exceptions.Timeout("read timed out")
            if scenario == "connection_error":
                raise requests.exceptions.ConnectionError("dns failure")
            if scenario == "empty_content":
                return _mock_gemini_ok("   ")
            if scenario == "invalid_citation":
                return _mock_gemini_ok("Paid vacation is twenty days [C99].")
            if scenario == "missing_citation":
                return _mock_gemini_ok("Paid vacation is twenty days.")
            return _mock_gemini_ok("Paid vacation is twenty days [C1].")

        with patch("src.qa.answer_generator.requests.post", side_effect=_fake_post):
            r = client.post(
                "/api/chat/ask",
                json={
                    "question": "How many days of paid vacation does the policy grant?",
                    "workspace_id": ws["workspace_id"],
                },
            )
        assert r.status_code == 200
        body = r.json()
        assert body["success"] is False
        assert body["answer_mode"] == "generation_unavailable"
        assert body["diagnostics"]["provider_error_category"] == expected_cat
        assert "Annual leave policy grants" not in body["answer"]
        assert "secret-gemini-key-12345" not in r.text

        conv = get_conversation(body["conversation_id"], conversations_dir=data_dir / "conversations")
        assert len(conv["messages"]) == 2
        assert conv["messages"][1]["status"] == "failed"


class TestChatSessionIsolation:
    def test_cross_session_conversation_rejected_in_hosted_mode(self, tmp_path, monkeypatch, shared_embedder):
        monkeypatch.setattr(Config, "APP_PROFILE", "community_cloud")
        monkeypatch.setenv("APP_DATA_DIR", str(tmp_path / "cloud_data"))
        monkeypatch.setattr(Config, "DATA_DIR", tmp_path / "cloud_data")
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "secret-key")
        monkeypatch.setattr(Config, "RERANKER_ENABLED", False)
        monkeypatch.setattr(Config, "GRAPH_RETRIEVAL_ENABLED", False)
        monkeypatch.setattr(Config, "AGENTIC_RAG_ENABLED", False)

        app = create_app()
        app.dependency_overrides[get_embedding_service] = lambda: shared_embedder

        with TestClient(app) as client_a, TestClient(app) as client_b:
            r_a = client_a.post(
                "/api/chat/ask",
                json={"question": "What is in my docs?"},
            )
            assert r_a.status_code == 200
            conv_a = r_a.json()["conversation_id"]

            r_b = client_b.post(
                "/api/chat/ask",
                json={"question": "Follow up?", "conversation_id": conv_a},
            )
            assert r_b.status_code == 404
