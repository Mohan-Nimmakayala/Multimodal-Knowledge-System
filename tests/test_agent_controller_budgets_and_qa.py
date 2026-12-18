import hashlib
from unittest.mock import patch

from src.agentic_rag.agent_controller import run_agentic_rag
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.knowledge_graph.graph_store import GraphStore
from src.qa.answer_generator import AnswerGenerator
from src.services.conversation_service import add_message, create_conversation, get_conversation
from src.services.question_service import answer_question


def _setup_agent_env(tmp_path):
    embedder = EmbeddingService()
    vstore = VectorStore(persist_dir=tmp_path / "chroma")
    gstore = GraphStore(db_path=tmp_path / "graph.db")
    chunks = [
        {
            "chunk_id": "c_java",
            "content": "java.util.Map provides the getOrDefault method for safe lookups.",
            "file_id": "f1",
            "version_id": "v1",
            "file_name": "java_map.txt",
            "file_type": "txt",
            "source_type": "txt",
            "workspace_id": "ws_1",
            "collection_id": "col_1",
            "is_current_version": True,
            "chunk_index": 0,
            "unit_index": 0,
        },
        {
            "chunk_id": "c_arch",
            "content": "HybridRetriever queries VectorStore for dense candidates.",
            "file_id": "f2",
            "version_id": "v1",
            "file_name": "arch.txt",
            "file_type": "txt",
            "source_type": "txt",
            "workspace_id": "ws_1",
            "collection_id": "col_1",
            "is_current_version": True,
            "chunk_index": 0,
            "unit_index": 0,
        },
    ]
    vecs = embedder.embed_texts([c["content"] for c in chunks])
    vstore.upsert_chunks(
        [{"id": c["chunk_id"], "text": c["content"], "metadata": {k: v for k, v in c.items() if k != "content"}} for c in chunks],
        vecs,
    )
    gstore.persist_chunk_extraction(
        chunk=chunks[1],
        extraction={
            "entities": [{"name": "HybridRetriever", "entity_type": "Component"}, {"name": "VectorStore", "entity_type": "Component"}],
            "relationships": [{"subject": "HybridRetriever", "predicate": "QUERIES", "object": "VectorStore", "object_kind": "entity", "evidence": "HybridRetriever queries VectorStore"}],
            "rejected_count": 0,
            "raw_relationships_count": 1,
        },
        content_hash=hashlib.sha256(b"c_arch").hexdigest(),
        fingerprint=hashlib.sha256(b"fp_arch").hexdigest(),
        model_id="qwen3.5:4b",
        schema_version="kg_v1",
    )
    return embedder, vstore, gstore


def test_agent_early_stop_budget_and_conversation_persistence(tmp_path):
    embedder, vstore, gstore = _setup_agent_env(tmp_path)

    mock_resp = type("Resp", (), {
        "status_code": 200,
        "raise_for_status": staticmethod(lambda: None),
        "json": staticmethod(lambda: {"choices": [{"message": {"content": "HybridRetriever queries VectorStore [C1]."}}]}),
    })()
    with patch("src.qa.answer_generator.requests.post", return_value=mock_resp):
        gen = AnswerGenerator(provider="openai_compatible", api_key="test-key", model="gemini-3.6-flash")
        res = answer_question(
            "What does HybridRetriever query?",
            embedding_service=embedder,
            vector_store=vstore,
            graph_store=gstore,
            answer_generator=gen,
            retrieval_mode="agentic",
            lexical_index_dir=tmp_path / "lex",
            rerank=False,
            workspace_id="ws_1",
            collection_id="col_1",
            use_llm_agent_planner=False,
            use_conversation_context=False,
        )

    assert res["success"] is True
    assert res["retrieval_mode"] == "agentic"
    assert res["retrieval_status_label"] == "Agentic RAG — Graph selected"
    adiag = res["agent_diagnostics"]
    assert adiag["retrieval_rounds"] == 1
    assert adiag["tool_calls_used"] <= 4
    assert adiag["stop_reason"] == "sufficient_evidence"

    conv_dir = tmp_path / "conversations"
    cid = create_conversation("ws_1", "col_1", conversations_dir=conv_dir)["conversation_id"]
    add_message(
        cid,
        role="assistant",
        content=res["answer"],
        citations=res["citations"],
        agent_diagnostics=adiag,
        conversations_dir=conv_dir,
    )
    loaded = get_conversation(cid, conv_dir)
    assert loaded["messages"][0]["agent_diagnostics"]["agent_run_id"] == adiag["agent_run_id"]
    assert loaded["messages"][0]["agent_diagnostics"]["stop_reason"] == "sufficient_evidence"


def test_agent_budget_limits_and_controller_fallback(tmp_path):
    embedder, vstore, gstore = _setup_agent_env(tmp_path)

    # Budget cap: max_tool_calls=1, max_retrieval_rounds=1
    res_cap = run_agentic_rag(
        "What does getOrDefault do?",
        embedding_service=embedder,
        vector_store=vstore,
        graph_store=gstore,
        answer_generator=AnswerGenerator(provider="none"),
        lexical_index_dir=tmp_path / "lex",
        rerank=False,
        workspace_id="ws_1",
        collection_id="col_1",
        use_llm_planner=False,
        use_conversation_context=False,
        max_retrieval_rounds=1,
        max_tool_calls=1,
    )
    assert res_cap["agent_diagnostics"]["tool_calls_used"] <= 1
    assert res_cap["agent_diagnostics"]["retrieval_rounds"] <= 1

    # Controller failure triggers conventional Hybrid RAG fallback
    with patch("src.agentic_rag.agent_controller.create_retrieval_plan", side_effect=RuntimeError("boom")):
        res_fb = run_agentic_rag(
            "What does getOrDefault do?",
            embedding_service=embedder,
            vector_store=vstore,
            graph_store=gstore,
            answer_generator=AnswerGenerator(provider="none"),
            lexical_index_dir=tmp_path / "lex",
            rerank=False,
            workspace_id="ws_1",
            collection_id="col_1",
            use_llm_planner=False,
            use_conversation_context=False,
        )
    assert res_fb["retrieval_mode"] == "hybrid"
    assert res_fb["retrieval_status_label"] == "Agentic RAG — Conventional fallback"
    assert res_fb["agent_diagnostics"]["fallback_used"] is True
