from pathlib import Path

import pytest

from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.qa.answer_generator import AnswerGenerator
from src.retrieval.hybrid_retriever import retrieve_hybrid_chunks
from src.retrieval.reranker import CrossEncoderReranker
from src.services.knowledge_service import index_file
from src.services.question_service import answer_question

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


class _HeuristicMockCrossEncoder:
    """Deterministic keyword-overlap scorer simulating CrossEncoder reranking offline."""

    def predict(self, pairs, batch_size=16):
        scores = []
        for query, passage in pairs:
            q_terms = {t.lower().strip("?.,") for t in query.split() if len(t) > 2}
            p_low = passage.lower()
            overlap = sum(1 for t in q_terms if t in p_low)
            scores.append(float(overlap) + (0.01 * min(len(passage), 100)))
        return scores


@pytest.fixture(scope="module")
def stage11_embedder():
    return EmbeddingService()


@pytest.fixture(scope="module")
def stage11_store(tmp_path_factory, stage11_embedder):
    db_dir = tmp_path_factory.mktemp("s11_chroma")
    store = VectorStore(persist_dir=db_dir, collection_name="s11_coll")
    for fname in ("sample_policy.pdf", "sample_guide.docx", "sample_notes.txt"):
        index_file(
            fname,
            (SAMPLE_DIR / fname).read_bytes(),
            embedding_service=stage11_embedder,
            vector_store=store,
        )
    return store


def test_hybrid_reranking_candidate_depth_and_metadata(tmp_path, stage11_embedder, stage11_store):
    mock_reranker = CrossEncoderReranker(model_loader=lambda m, l: _HeuristicMockCrossEncoder())
    lex_dir = tmp_path / "s11_lex"

    out = retrieve_hybrid_chunks(
        "What is the maximum reimbursement for conference travel and Python setup?",
        mode="hybrid",
        embedding_service=stage11_embedder,
        vector_store=stage11_store,
        lexical_index_dir=lex_dir,
        top_k=2,
        rerank=True,
        reranker=mock_reranker,
        rerank_candidate_k=10,
        query_refinement=False,
    )

    assert out["success"] is True
    assert out["reranker_status"] == "applied"
    assert out["retrieval_status_label"] == "Hybrid Search + Cross-Encoder"
    assert len(out["results"]) == 2
    assert out["candidate_count"] >= len(out["results"])
    first = out["results"][0]
    assert first["reranker_score"] is not None
    assert first["pre_rerank_rank"] is not None
    assert first["final_rank"] == 1


def test_question_service_preserves_original_question_and_fallback_label(
    tmp_path, stage11_embedder, stage11_store
):
    broken_reranker = CrossEncoderReranker(
        model_loader=lambda m, l: (_ for _ in ()).throw(RuntimeError("model load failed"))
    )
    lex_dir = tmp_path / "s11_lex_fb"
    original_q = "Compare remote work guidelines and equipment reimbursement policies."

    res = answer_question(
        question=original_q,
        embedding_service=stage11_embedder,
        vector_store=stage11_store,
        lexical_index_dir=lex_dir,
        answer_generator=AnswerGenerator(provider="", api_key="", model=""),
        rerank=True,
        reranker=broken_reranker,
        query_refinement=True,
        llm_refinement_caller=lambda q, qt: ["remote work policy", "equipment reimbursement"],
    )

    assert res["question"] == original_q
    assert res["reranker_status"] == "fallback"
    assert res["retrieval_status_label"] == "Hybrid Search (Reranker Fallback)"
    assert res["query_refinement"]["refinement_applied"] is True
    assert len(res["retrieved_chunks"]) > 0
    assert any("Cross-encoder reranker unavailable" in w for w in res.get("warnings", []))
