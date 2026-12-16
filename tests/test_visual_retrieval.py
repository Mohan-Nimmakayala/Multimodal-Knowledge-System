from pathlib import Path
from unittest.mock import patch

import pytest

from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.qa.answer_generator import AnswerGenerator, QWEN_SYSTEM_PROMPT
from src.services.knowledge_service import index_file
from src.services.question_service import answer_question

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


@pytest.fixture(scope="module")
def shared_embedder():
    return EmbeddingService()


def test_visual_retrieval_and_provenance_distinction(
    tmp_path, monkeypatch, shared_embedder
):
    monkeypatch.setattr(Config, "ENABLE_IMAGE_VISION", True)
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="vis_ret")

    # Index sample PDF + image with mocked vision description of Graph RAG
    index_file(
        "sample_policy.pdf",
        (SAMPLE_DIR / "sample_policy.pdf").read_bytes(),
        embedding_service=shared_embedder,
        vector_store=store,
    )

    graph_rag_vision = {
        "success": True,
        "image_name": "rag_infographic.png",
        "image_summary": "Compares RAG, Agentic RAG, and Graph RAG.",
        "title": "RAG vs Agentic RAG vs Graph RAG",
        "regions": [],
        "visible_text": [],
        "nodes": [],
        "connections": [],
        "flows": [],
        "relationships": [],
        "uncertainties": [],
        "searchable_text": (
            "Diagram Title: RAG vs Agentic RAG vs Graph RAG\n\n"
            "Processing Workflows:\n"
            "- Graph RAG: User query -> Query classification -> Specific query leads to "
            "Local search using entity matching and knowledge graph traversal -> "
            "Broad query leads to Global search using community reports and LLM synthesis."
        ),
        "model": "qwen3.5:4b",
        "warnings": [],
        "error": None,
    }

    png_bytes = (SAMPLE_DIR / "sample_notice.png").read_bytes()
    with patch(
        "src.ingestion.ingestion_pipeline.analyze_image_visuals",
        return_value=graph_rag_vision,
    ):
        index_file(
            "rag_infographic.png",
            png_bytes,
            embedding_service=shared_embedder,
            vector_store=store,
        )

    assert "verbatim quotation" in QWEN_SYSTEM_PROMPT.lower()

    qa = answer_question(
        "Explain how Graph RAG works in simple way.",
        embedding_service=shared_embedder,
        vector_store=store,
        answer_generator=AnswerGenerator(provider="", api_key="", model=""),
    )
    assert qa["answer_mode"] == "generation_unavailable"
    assert qa["citations"][0]["file_name"] == "rag_infographic.png"
    passages = qa["citations"][0]["passages"]
    assert any(p["source_type"] == "image_visual_analysis" for p in passages)

    # Document-only query retrieves PDF without image contamination
    doc_qa = answer_question(
        "What documents must internship applicants submit?",
        embedding_service=shared_embedder,
        vector_store=store,
        answer_generator=AnswerGenerator(provider="", api_key="", model=""),
    )
    assert doc_qa["citations"][0]["file_name"] == "sample_policy.pdf"

    # Unsupported query stays insufficient_evidence
    unsup = answer_question(
        "What is the weather forecast in Tokyo tomorrow?",
        embedding_service=shared_embedder,
        vector_store=store,
        answer_generator=AnswerGenerator(provider="", api_key="", model=""),
    )
    assert unsup["answer_mode"] == "insufficient_evidence"
