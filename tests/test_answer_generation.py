from pathlib import Path
from unittest.mock import patch

import pytest

from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.qa.answer_generator import SYSTEM_PROMPT, AnswerGenerator
from src.services.knowledge_service import index_file
from src.services.question_service import answer_question

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


@pytest.fixture(scope="module")
def shared_embedder():
    return EmbeddingService()


@pytest.fixture(scope="module")
def indexed_store(tmp_path_factory, shared_embedder):
    db_dir = tmp_path_factory.mktemp("qa_chroma")
    store = VectorStore(persist_dir=db_dir, collection_name="test_qa")
    for fname in (
        "sample_policy.pdf",
        "sample_guide.docx",
        "sample_notes.txt",
        "sample_notice.png",
        "sample_notice.jpg",
    ):
        index_file(
            fname,
            (SAMPLE_DIR / fname).read_bytes(),
            embedding_service=shared_embedder,
            vector_store=store,
        )
    return store


def test_system_prompt_treats_documents_as_untrusted_and_requires_citations():
    assert "untrusted" in SYSTEM_PROMPT.lower()
    assert "only" in SYSTEM_PROMPT.lower()
    assert "INSUFFICIENT_EVIDENCE" in SYSTEM_PROMPT


def test_llm_generated_answer_retains_valid_citations():
    gen = AnswerGenerator(provider="openai", api_key="test-key", model="gpt-test")
    chunks = [
        {
            "chunk_id": "c1",
            "file_name": "sample_policy.pdf",
            "file_type": "pdf",
            "page_number": 2,
            "content": "Completed onboarding packets are due within five business days.",
            "relevance_score": 0.66,
        }
    ]
    with patch(
        "src.qa.answer_generator._call_openai_compatible",
        return_value="Packets are due within five business days [C1].",
    ):
        res = gen.generate_answer("When are packets due?", chunks)

    assert res["success"] is True
    assert res["answer_mode"] == "llm_generated"
    assert res["evidence_sufficient"] is True
    assert len(res["citations"]) == 1
    assert res["citations"][0]["label"] == "sample_policy.pdf — Page 2"


def test_llm_rejects_fabricated_citations():
    gen = AnswerGenerator(provider="openai", api_key="test-key", model="gpt-test")
    chunks = [
        {
            "chunk_id": "c1",
            "file_name": "sample_notes.txt",
            "file_type": "txt",
            "content": "Supports PDF, DOCX, TXT, PNG, and JPG.",
            "relevance_score": 0.65,
        }
    ]
    with patch(
        "src.qa.answer_generator._call_openai_compatible",
        return_value="Supported formats include PDF [C99].",
    ):
        res = gen.generate_answer("What formats are supported?", chunks)

    assert res["success"] is False
    assert res["answer_mode"] == "generation_unavailable"
    assert res["evidence_sufficient"] is False
    assert "invalid citation" in (res.get("error") or "").lower()


def test_llm_abstention_on_insufficient_evidence():
    gen = AnswerGenerator(provider="openai", api_key="test-key", model="gpt-test")
    chunks = [
        {
            "chunk_id": "c1",
            "file_name": "sample_policy.pdf",
            "file_type": "pdf",
            "page_number": 1,
            "content": "Applicants must submit a government ID.",
            "relevance_score": 0.35,
        }
    ]
    with patch(
        "src.qa.answer_generator._call_openai_compatible",
        return_value="INSUFFICIENT_EVIDENCE: The documents do not state a stipend amount.",
    ):
        res = gen.generate_answer("What is the internship stipend?", chunks)

    assert res["success"] is True
    assert res["answer_mode"] == "insufficient_evidence"
    assert res["evidence_sufficient"] is False


def test_llm_provider_error_does_not_fabricate_answer():
    gen = AnswerGenerator(provider="openai", api_key="test-key", model="gpt-test")
    chunks = [
        {
            "chunk_id": "c1",
            "file_name": "sample_notes.txt",
            "file_type": "txt",
            "content": "Retrieval-only fallback mode activates automatically.",
            "relevance_score": 0.60,
        }
    ]
    with patch(
        "src.qa.answer_generator._call_openai_compatible",
        side_effect=RuntimeError("API timeout"),
    ):
        res = gen.generate_answer("How does fallback work?", chunks)

    assert res["success"] is False
    assert res["answer_mode"] == "generation_unavailable"
    assert res["evidence_sufficient"] is False
    assert "Fallback works." not in res["answer"]
    assert "API timeout" in res["error"]


def test_e2e_question_service_retrieval_fallback_and_unsupported(
    shared_embedder, indexed_store
):
    fallback_gen = AnswerGenerator(provider="", api_key="", model="")

    # 3 answerable questions (PDF, DOCX, PNG)
    for q, expected_file in (
        ("When are completed onboarding packets due?", "sample_policy.pdf"),
        ("What Python version should new team members install?", "sample_guide.docx"),
        ("What are the library hours and badge access rules?", "sample_notice.png"),
    ):
        res = answer_question(
            q,
            embedding_service=shared_embedder,
            vector_store=indexed_store,
            answer_generator=fallback_gen,
        )
        assert res["success"] is False
        assert res["answer_mode"] == "generation_unavailable"
        assert res["evidence_sufficient"] is False
        assert "temporarily unavailable" in res["answer"].lower()
        assert any(c["file_name"] == expected_file for c in res["citations"])

    # Multi-source question
    multi = answer_question(
        "What are the rules for API keys and credentials?",
        embedding_service=shared_embedder,
        vector_store=indexed_store,
        answer_generator=fallback_gen,
    )
    cited_files = {c["file_name"] for c in multi["citations"]}
    assert {"sample_notice.jpg", "sample_guide.docx"}.issubset(cited_files)

    # 3 unsupported questions
    for q in (
        "What is the weather forecast in Tokyo tomorrow?",
        "How do I bake a chocolate cake?",
        "What was Apple stock price in 2020?",
    ):
        unsup = answer_question(
            q,
            embedding_service=shared_embedder,
            vector_store=indexed_store,
            answer_generator=fallback_gen,
        )
        assert unsup["answer_mode"] == "insufficient_evidence"
        assert unsup["evidence_sufficient"] is False
        assert unsup["citations"] == []

    # Related but incomplete question (stipend not in policy)
    inc = answer_question(
        "What is the salary or stipend for the internship?",
        embedding_service=shared_embedder,
        vector_store=indexed_store,
        answer_generator=fallback_gen,
    )
    assert inc["answer_mode"] in ("insufficient_evidence", "generation_unavailable")
    assert inc["evidence_sufficient"] is False
