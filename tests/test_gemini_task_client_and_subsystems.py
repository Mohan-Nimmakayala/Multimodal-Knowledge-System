import json
import sqlite3
from unittest.mock import MagicMock, patch

import pytest
import requests

from backend.api.routers.chat import _build_gemini_generator
from config import Config
from src.agentic_rag.evidence_assessor import assess_evidence_sufficiency
from src.agentic_rag.retrieval_planner import create_retrieval_plan
from src.analytics.analytics_store import AnalyticsStore
from src.analytics.telemetry_service import record_qa_telemetry
from src.knowledge_graph.graph_extractor import extract_chunk_graph
from src.knowledge_graph.graph_query_planner import plan_graph_query
from src.knowledge_graph.graph_store import GraphStore
from src.qa.gemini_client import (
    GeminiCallError,
    call_gemini_json,
    call_gemini_text,
    sanitize_gemini_error,
)
from src.retrieval.query_refiner import refine_query
from src.services.conversation_context import contextualize_follow_up
from src.services.document_classification_service import classify_document_with_gemini


def _mock_post_ok(content: str):
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    return resp


class TestGeminiConfigCorrection:
    def test_chat_generator_uses_gemini_config_exclusively(self, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "")
        monkeypatch.setattr(Config, "LLM_API_KEY", "should-be-ignored-generic-key")
        monkeypatch.setattr(Config, "GEMINI_MODEL", "gemini-3.6-flash")
        monkeypatch.setattr(Config, "LLM_MODEL", "gpt-4o-ignored")

        gen = _build_gemini_generator()
        assert gen.provider == "auto"
        assert gen.api_key == ""
        assert gen.model == "gemini-3.6-flash"
        assert gen.base_url == "https://generativelanguage.googleapis.com/v1beta/openai"


class TestGeminiTaskClient:
    def test_text_and_structured_json_success(self, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-secret-999")
        monkeypatch.setattr(Config, "GEMINI_MODEL", "gemini-3.6-flash")

        with patch("src.qa.gemini_client.requests.post", return_value=_mock_post_ok("Hello world")) as m:
            txt = call_gemini_text("sys", "usr")
            assert txt == "Hello world"
            assert m.call_args.args[0].startswith("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
            assert "temperature" not in m.call_args.kwargs["json"]

        fenced = "```json\n{\"ok\": true, \"items\": [1]}\n```"
        with patch("src.qa.gemini_client.requests.post", return_value=_mock_post_ok(fenced)):
            parsed = call_gemini_json("sys", "usr", required_keys=("ok", "items"))
            assert parsed == {"ok": True, "items": [1]}

    @pytest.mark.parametrize(
        "exc_mode,expected_cat",
        [
            ("missing_key", "missing_credentials"),
            ("http_401", "auth_error"),
            ("http_429", "rate_limit_or_quota"),
            ("http_503", "server_error"),
            ("timeout", "timeout"),
            ("conn", "connection_error"),
            ("empty", "malformed_response"),
            ("bad_json", "malformed_response"),
            ("non_dict", "invalid_schema"),
            ("missing_key_schema", "invalid_schema"),
        ],
    )
    def test_error_categories_and_credential_redaction(self, monkeypatch, exc_mode, expected_cat):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "" if exc_mode == "missing_key" else "gem-secret-xyz")
        monkeypatch.setattr(Config, "GEMINI_MODEL", "gemini-3.6-flash")

        def _fake_post(*args, **kwargs):
            if exc_mode in ("http_401", "http_429", "http_503"):
                code = int(exc_mode.split("_")[1])
                r = MagicMock()
                r.status_code = code
                r.raise_for_status.side_effect = requests.exceptions.HTTPError(f"err {code}", response=r)
                return r
            if exc_mode == "timeout":
                raise requests.exceptions.Timeout("timed out")
            if exc_mode == "conn":
                raise requests.exceptions.ConnectionError("Bearer gem-secret-xyz failed")
            if exc_mode == "empty":
                return _mock_post_ok("   ")
            if exc_mode == "bad_json":
                return _mock_post_ok("not json")
            if exc_mode == "non_dict":
                return _mock_post_ok("[1, 2, 3]")
            if exc_mode == "missing_key_schema":
                return _mock_post_ok('{"other": 1}')
            return _mock_post_ok("{}")

        with patch("src.qa.gemini_client.requests.post", side_effect=_fake_post):
            with pytest.raises(GeminiCallError) as exc_info:
                call_gemini_json("sys", "usr", required_keys=("required_field",))
            assert exc_info.value.category == expected_cat
            assert "gem-secret-xyz" not in str(exc_info.value)

        redacted = sanitize_gemini_error("Failed with Bearer gem-secret-xyz", "gem-secret-xyz")
        assert "gem-secret-xyz" not in redacted
        assert "[REDACTED]" in redacted


class TestMigratedSubsystems:
    def test_query_refinement_gemini_and_fallback(self, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-key")
        monkeypatch.setattr(Config, "QUERY_REFINEMENT_ENABLED", True)

        with patch(
            "src.qa.gemini_client.requests.post",
            return_value=_mock_post_ok(json.dumps({"refined_queries": ["Java ArrayList vs LinkedList performance"]})),
        ):
            res = refine_query("Compare ArrayList and LinkedList in Java", use_llm=True)
            assert res["method"] == "gemini_llm"
            assert len(res["queries"]) == 2

        with patch("src.qa.gemini_client.requests.post", side_effect=requests.exceptions.Timeout("timeout")):
            res_fb = refine_query("Compare ArrayList and LinkedList in Java", use_llm=True)
            assert res_fb["queries"][0] == "Compare ArrayList and LinkedList in Java"
            assert res_fb["method"] in ("heuristic_comparison", "fallback")

    def test_conversation_contextualization_gemini_and_fallback(self, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-key")
        monkeypatch.setattr(Config, "CONVERSATION_CONTEXT_ENABLED", True)
        history = [
            {"role": "user", "content": "What is ArrayList in Java?"},
            {"role": "assistant", "content": "ArrayList is a resizable array implementation [C1]."},
        ]

        with patch(
            "src.qa.gemini_client.requests.post",
            return_value=_mock_post_ok(json.dumps({
                "requires_context": True,
                "contextualized_query": "Is ArrayList thread-safe in Java?",
                "identified_references": ["it"],
            })),
        ):
            ctx = contextualize_follow_up("Is it thread-safe?", history, use_llm=True)
            assert ctx["method"] == "gemini_llm"
            assert ctx["contextualized_query"] == "Is ArrayList thread-safe in Java?"

        with patch("src.qa.gemini_client.requests.post", side_effect=requests.exceptions.ConnectionError("down")):
            ctx_fb = contextualize_follow_up("Is it thread-safe?", history, use_llm=True)
            assert ctx_fb["method"] == "fallback"
            assert ctx_fb["contextualized_query"] == "Is it thread-safe?"

    def test_document_classification_gemini_and_fallback(self, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-key")
        units = [{"text": "This technical documentation describes the REST API endpoints and authentication flow."}]

        with patch(
            "src.qa.gemini_client.requests.post",
            return_value=_mock_post_ok(json.dumps({
                "document_type": "Technical documentation",
                "topics": ["REST API", "authentication"],
                "tags": ["api", "auth"],
                "rationale": "Describes API endpoints.",
            })),
        ):
            res = classify_document_with_gemini("api_guide.txt", units)
            assert res["success"] is True
            assert res["classification_status"] == "suggested"
            assert res["document_type"] == "Technical documentation"

        with patch("src.qa.gemini_client.requests.post", return_value=_mock_post_ok("not valid json")):
            res_bad = classify_document_with_gemini("api_guide.txt", units)
            assert res_bad["success"] is False
            assert res_bad["classification_status"] == "pending"

    def test_knowledge_graph_extraction_and_query_planner(self, tmp_path, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-key")
        monkeypatch.setattr(Config, "GRAPH_RETRIEVAL_ENABLED", True)

        chunk = "Java uses ArrayList which implements the List interface."
        with patch(
            "src.qa.gemini_client.requests.post",
            return_value=_mock_post_ok(json.dumps({
                "entities": [
                    {"name": "ArrayList", "type": "class"},
                    {"name": "List", "type": "interface"},
                ],
                "relationships": [
                    {
                        "subject": "ArrayList",
                        "predicate": "IMPLEMENTS",
                        "object": "List",
                        "evidence": "ArrayList which implements the List interface",
                    }
                ],
            })),
        ):
            ext = extract_chunk_graph(chunk)
            assert ext["success"] is True
            assert len(ext["relationships"]) == 1

        gstore = GraphStore(db_path=tmp_path / "graph.db")
        gstore.persist_chunk_extraction(
            chunk={
                "chunk_id": "c1",
                "file_id": "f1",
                "version_id": "v1",
                "file_name": "java.txt",
                "workspace_id": "ws_default",
                "collection_id": "col_default",
                "is_current_version": True,
            },
            extraction={
                "entities": [
                    {"name": "ArrayList", "entity_type": "class", "mention": "ArrayList"},
                    {"name": "List", "entity_type": "interface", "mention": "List"},
                ],
                "relationships": [
                    {
                        "subject": "ArrayList",
                        "predicate": "IMPLEMENTS",
                        "object": "List",
                        "object_kind": "entity",
                        "evidence": "ArrayList which implements the List interface.",
                        "confidence": 0.95,
                    }
                ],
                "rejected_count": 0,
                "raw_relationships_count": 1,
            },
            content_hash="h1",
            fingerprint="fp1",
            model_id="gemini-3.6-flash",
            schema_version="kg_v1",
        )

        with patch(
            "src.qa.gemini_client.requests.post",
            return_value=_mock_post_ok(json.dumps({
                "query_type": "comparison",
                "candidate_entities": ["ArrayList", "List"],
                "predicates": ["IMPLEMENTS"],
                "traversal_direction": "outgoing",
                "max_hops": 1,
                "requires_graph": True,
            })),
        ):
            plan = plan_graph_query(
                "Compare ArrayList and List relationships",
                graph_store=gstore,
                workspace_id="ws_default",
                collection_id="col_default",
                use_llm=True,
            )
            assert plan["planner_method"] == "deterministic+gemini"
            assert plan["requires_graph"] is True

    def test_agentic_planner_assessor_and_analytics(self, tmp_path, monkeypatch):
        monkeypatch.setattr(Config, "GEMINI_API_KEY", "gem-key")
        monkeypatch.setattr(Config, "AGENTIC_RAG_ENABLED", True)

        with patch(
            "src.qa.gemini_client.requests.post",
            return_value=_mock_post_ok(json.dumps({
                "retrieval_strategy": "hybrid",
                "retrieval_queries": ["Java Generics type safety", "Java Generics erasure"],
                "brief_rationale": "Multi-part generics question.",
            })),
        ):
            plan = create_retrieval_plan(
                "Compare Java Generics compile-time type safety and type erasure",
                use_llm=True,
            )
            assert plan["retrieval_strategy"] == "hybrid"
            assert len(plan["retrieval_queries"]) <= 3

        with patch(
            "src.qa.gemini_client.requests.post",
            return_value=_mock_post_ok(json.dumps({
                "assessment": "sufficient",
                "missing_requirements": [],
                "brief_reason": "Passages cover both parts.",
            })),
        ):
            assess = assess_evidence_sufficiency(
                original_question="Explain Generics and type erasure",
                contextualized_query="Explain Generics and type erasure",
                plan={"subquestions": ["Explain Generics", "Explain type erasure"], "query_type": "multi_part"},
                candidates=[
                    {"chunk_id": "c1", "file_name": "j.txt", "content": "Generics provide compile-time type safety."},
                    {"chunk_id": "c2", "file_name": "j.txt", "content": "Type erasure removes type parameters at runtime."},
                ],
                use_llm=True,
            )
            assert assess["assessor_method"] == "deterministic+gemini"

        astore = AnalyticsStore(db_path=tmp_path / "analytics.db")
        evt = record_qa_telemetry(
            {"success": True, "answer_mode": "llm_generated", "retrieval_mode": "hybrid", "citations": []},
            question="What is Java?",
            store=astore,
        )
        assert evt["recorded"] is True
        with sqlite3.connect(tmp_path / "analytics.db") as conn:
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            ev_table = next(t for t in tables if "event" in t.lower())
            row = conn.execute(f"SELECT model_id FROM {ev_table} WHERE event_id = ?", (evt["event_id"],)).fetchone()
        assert row is not None
        assert row[0] == (Config.GEMINI_MODEL or "gemini-3.6-flash")
