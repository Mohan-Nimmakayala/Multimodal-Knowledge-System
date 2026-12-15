import pytest

from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.qa.answer_generator import AnswerGenerator
from src.services.collection_service import create_collection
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
    col_a = create_collection(ws_a, "Java", manifest_path=w_path)["collection"]["collection_id"]
    col_b = create_collection(ws_b, "Python", manifest_path=w_path)["collection"]["collection_id"]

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
        collection_id=col_a,
        workspace_manifest_path=w_path,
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
        collection_id=col_b,
        workspace_manifest_path=w_path,
    )

    conv = create_conversation(workspace_id=ws_a, collection_id=col_a, answer_style="concise", conversations_dir=conv_dir)
    cid = conv["conversation_id"]

    # Mock Ollama answer generation so test is fast & offline
    monkeypatch.setattr(
        "src.qa.answer_generator.call_ollama_chat",
        lambda **kw: {
            "status": "answered",
            "answer_markdown": "Java abstract classes have single-inheritance limits [C1].",
            "citation_ids": ["C1"],
            "limitations": "",
        },
    )
    gen = AnswerGenerator(provider="ollama", model="qwen3.5:4b")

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
        collection_id=col_a,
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
        collection_id=col_a,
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
