from pathlib import Path
from unittest.mock import MagicMock

import pytest

from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.retrieval.retriever import (
    build_citations,
    cosine_distance_to_similarity,
    retrieve_relevant_chunks,
)
from src.services.knowledge_service import index_file

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


@pytest.fixture(scope="module")
def shared_embedder():
    return EmbeddingService()


@pytest.fixture(scope="module")
def indexed_store(tmp_path_factory, shared_embedder):
    db_dir = tmp_path_factory.mktemp("retrieval_chroma")
    store = VectorStore(persist_dir=db_dir, collection_name="test_retrieval")
    for fname in (
        "sample_policy.pdf",
        "sample_guide.docx",
        "sample_notes.txt",
        "sample_notice.png",
        "sample_notice.jpg",
    ):
        res = index_file(
            fname,
            (SAMPLE_DIR / fname).read_bytes(),
            embedding_service=shared_embedder,
            vector_store=store,
        )
        assert res["success"] is True
    return store


def test_cosine_distance_to_similarity_bounds():
    assert cosine_distance_to_similarity(0.0) == 1.0
    assert cosine_distance_to_similarity(0.25) == 0.75
    assert cosine_distance_to_similarity(1.2) == 0.0


def test_empty_question_rejected(shared_embedder, indexed_store):
    res = retrieve_relevant_chunks(
        "   ", embedding_service=shared_embedder, vector_store=indexed_store
    )
    assert res["success"] is False
    assert "empty" in res["error"].lower()


def test_empty_collection_handled(tmp_path, shared_embedder):
    empty_store = VectorStore(persist_dir=tmp_path / "empty_db", collection_name="empty_col")
    res = retrieve_relevant_chunks(
        "What documents are required?",
        embedding_service=shared_embedder,
        vector_store=empty_store,
    )
    assert res["success"] is True
    assert res["results"] == []
    assert any("empty" in w.lower() for w in res["warnings"])


def test_supported_questions_retrieve_expected_sources_and_metadata(
    shared_embedder, indexed_store
):
    pdf_res = retrieve_relevant_chunks(
        "What documents must internship applicants submit?",
        embedding_service=shared_embedder,
        vector_store=indexed_store,
    )
    assert pdf_res["success"] is True
    top_pdf = pdf_res["results"][0]
    assert top_pdf["file_name"] == "sample_policy.pdf"
    assert top_pdf["page_number"] == 1
    assert "government ID" in top_pdf["content"]

    docx_res = retrieve_relevant_chunks(
        "What Python version should new team members install?",
        embedding_service=shared_embedder,
        vector_store=indexed_store,
    )
    assert docx_res["results"][0]["file_name"] == "sample_guide.docx"
    assert "page_number" not in docx_res["results"][0]

    png_res = retrieve_relevant_chunks(
        "What are the library hours and badge access rules?",
        embedding_service=shared_embedder,
        vector_store=indexed_store,
    )
    assert png_res["results"][0]["file_name"] == "sample_notice.png"
    assert png_res["results"][0]["image_name"] == "sample_notice.png"
    assert "page_number" not in png_res["results"][0]


def test_top_k_and_descending_relevance_ordering(shared_embedder, indexed_store):
    res = retrieve_relevant_chunks(
        "What are the rules for API keys and credentials?",
        embedding_service=shared_embedder,
        vector_store=indexed_store,
        top_k=2,
        min_relevance_score=0.0,
    )
    assert len(res["results"]) == 2
    scores = [r["relevance_score"] for r in res["results"]]
    assert scores == sorted(scores, reverse=True)


def test_multi_document_retrieval(shared_embedder, indexed_store):
    res = retrieve_relevant_chunks(
        "What are the rules for API keys and credentials?",
        embedding_service=shared_embedder,
        vector_store=indexed_store,
        top_k=5,
        min_relevance_score=Config.MIN_RELEVANCE_SCORE,
    )
    retrieved_files = {r["file_name"] for r in res["results"]}
    assert "sample_notice.jpg" in retrieved_files
    assert "sample_guide.docx" in retrieved_files


def test_unsupported_questions_filtered_by_threshold(shared_embedder, indexed_store):
    for question in (
        "What is the weather forecast in Tokyo tomorrow?",
        "How do I bake a chocolate cake?",
        "What was Apple stock price in 2020?",
    ):
        res = retrieve_relevant_chunks(
            question,
            embedding_service=shared_embedder,
            vector_store=indexed_store,
        )
        assert res["success"] is True
        assert res["results"] == []
        assert res["below_threshold_count"] > 0


def test_missing_metadata_and_db_failure_handling(shared_embedder):
    mock_store = MagicMock()
    mock_store.count.return_value = 1
    mock_store.query_similar.return_value = {
        "ids": [["c_missing"]],
        "documents": [["Some text"]],
        "metadatas": [[{}]],
        "distances": [[0.2]],
    }
    res = retrieve_relevant_chunks(
        "Test query", embedding_service=shared_embedder, vector_store=mock_store
    )
    assert res["success"] is True
    assert any("incomplete source metadata" in w for w in res["warnings"])

    failing_store = MagicMock()
    failing_store.count.side_effect = RuntimeError("DB connection lost")
    err_res = retrieve_relevant_chunks(
        "Test query", embedding_service=shared_embedder, vector_store=failing_store
    )
    assert err_res["success"] is False
    assert "DB connection lost" in err_res["error"]


def test_build_citations_deduplicates_same_source_location():
    chunks = [
        {"chunk_id": "c1", "file_name": "a.pdf", "file_type": "pdf", "page_number": 2},
        {"chunk_id": "c2", "file_name": "a.pdf", "file_type": "pdf", "page_number": 2},
        {"chunk_id": "c3", "file_name": "b.docx", "file_type": "docx"},
    ]
    citations = build_citations(chunks)
    assert len(citations) == 2
    assert citations[0]["label"] == "a.pdf — Page 2"
    assert citations[0]["chunk_ids"] == ["c1", "c2"]
    assert citations[1]["label"] == "b.docx"
    assert "page_number" not in citations[1]
