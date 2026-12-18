import pytest

from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.qa.answer_generator import AnswerGenerator
from src.services.conversation_service import add_message, create_conversation, get_conversation
from src.services.library_service import upload_and_index_file
from src.services.question_service import answer_question
from src.services.workspace_service import create_workspace


@pytest.fixture(scope="module")
def s16_embedder():
    return EmbeddingService()


def test_multi_turn_scope_isolation_and_independent_citations(tmp_path, s16_embedder, monkeypatch):
    w_path = tmp_path / "ws.json"
    m_path = tmp_path / "lib.json"
    up_dir = tmp_path / "uploads"
    va_dir = tmp_path / "va"
    lex_dir = tmp_path / "lex"
    conv_dir = tmp_path / "convs"
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="conv_test")

    ws_a = create_workspace("Java WS", manifest_path=w_path)["workspace"]["workspace_id"]
    ws_b = create_workspace("Python WS", manifest_path=w_path)["workspace"]["workspace_id"]

    upload_and_index_file(
        "java_oop.txt",
        b"Java abstract classes support instance state and constructors. Their main limitation is single inheritance.",
        embedding_service=s16_embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_id=ws_a,
        workspace_manifest_path=w_path,
        conversations_dir=conv_dir,
    )
    upload_and_index_file(
        "python_oop.txt",
        b"Python ABCs allow multiple inheritance and mixins. Their limitation is runtime overhead.",
        embedding_service=s16_embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_id=ws_b,
        workspace_manifest_path=w_path,
        conversations_dir=conv_dir,
    )

    conv = create_conversation(workspace_id=ws_a, answer_style="concise", conversations_dir=conv_dir)
    cid = conv["conversation_id"]

    # Mock Gemini answer generation so test is fast & offline
    mock_resp = type("Resp", (), {
        "status_code": 200,
        "raise_for_status": staticmethod(lambda: None),
        "json": staticmethod(lambda: {"choices": [{"message": {"content": "Java abstract classes have single-inheritance limits [C1]."}}]}),
    })()
    monkeypatch.setattr("src.qa.answer_generator.requests.post", lambda *a, **kw: mock_resp)
    gen = AnswerGenerator(provider="openai_compatible", api_key="test-key", model="gemini-3.6-flash")

    # Turn 1
    r1 = answer_question(
        "Explain Java abstract classes.",
        embedding_service=s16_embedder,
        vector_store=store,
        answer_generator=gen,
        lexical_index_dir=lex_dir,
        rerank=False,
        query_refinement=False,
        workspace_id=ws_a,
        scope_type="workspace",
        scope_id=ws_a,
    )
    add_message(cid, "user", "Explain Java abstract classes.", original_question="Explain Java abstract classes.", conversations_dir=conv_dir)
    add_message(cid, "assistant", r1["answer"], citations=r1["citations"], answer_mode=r1["answer_mode"], conversations_dir=conv_dir)

    # Turn 2 follow-up: must stay in ws_a/col_a (0 contamination from ws_b)
    prior = get_conversation(cid, conv_dir)["messages"]
    r2 = answer_question(
        "What are their limitations?",
        embedding_service=s16_embedder,
        vector_store=store,
        answer_generator=gen,
        lexical_index_dir=lex_dir,
        rerank=False,
        query_refinement=False,
        workspace_id=ws_a,
        scope_type="workspace",
        scope_id=ws_a,
        conversation_messages=prior,
        answer_style_preference="concise",
        contextualizer_caller=lambda q, h, c: {
            "requires_context": True,
            "contextualized_query": "What are the limitations of Java abstract classes?",
            "identified_references": ["Java abstract classes"],
        },
    )
    assert r2["question"] == "What are their limitations?"
    assert "Java abstract classes" in r2["contextualized_query"]
    assert all(ch.get("workspace_id") == ws_a for ch in r2["retrieved_chunks"])
    assert r2["citations"][0]["file_name"] == "java_oop.txt"
