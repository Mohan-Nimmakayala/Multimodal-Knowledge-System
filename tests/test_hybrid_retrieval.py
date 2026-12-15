from pathlib import Path
from unittest.mock import patch

import pytest

from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.retrieval.hybrid_retriever import (
    reciprocal_rank_fusion,
    retrieve_hybrid_chunks,
)
from src.services.knowledge_service import index_file


@pytest.fixture(scope="module")
def shared_embedder():
    return EmbeddingService()


def test_reciprocal_rank_fusion_calculation_and_deduplication():
    dense = [
        {"chunk_id": "c1", "file_name": "a.txt", "content": "A", "relevance_score": 0.8, "distance": 0.2},
        {"chunk_id": "c2", "file_name": "b.txt", "content": "B", "relevance_score": 0.7, "distance": 0.3},
    ]
    bm25 = [
        {"chunk_id": "c2", "file_name": "b.txt", "content": "B", "bm25_score": 5.5},
        {"chunk_id": "c3", "file_name": "c.txt", "content": "C", "bm25_score": 4.0},
    ]

    fused = reciprocal_rank_fusion(
        dense, bm25, rrf_k=60, dense_weight=1.0, bm25_weight=1.0, final_top_k=5
    )
    assert [f["chunk_id"] for f in fused] == ["c2", "c1", "c3"]

    top = fused[0]
    expected_rrf = round((1.0 / 62) + (1.0 / 61), 6)
    assert top["rrf_score"] == expected_rrf
    assert top["dense_rank"] == 2
    assert top["bm25_rank"] == 1
    assert set(top["retrieval_methods"]) == {"dense", "bm25"}
    assert top["final_rank"] == 1


def test_hybrid_modes_and_branch_fallback(tmp_path, shared_embedder):
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="hyb_col")
    lex_dir = tmp_path / "lex"

    index_file(
        "exceptions.txt",
        b"ConcurrentModificationException is thrown by fail-fast iterators in HashMap.",
        embedding_service=shared_embedder,
        vector_store=store,
    )
    index_file(
        "policy.txt",
        b"Internship applicants must submit a valid government ID.",
        embedding_service=shared_embedder,
        vector_store=store,
    )

    for mode in ("dense", "bm25", "hybrid"):
        res = retrieve_hybrid_chunks(
            "ConcurrentModificationException",
            mode=mode,
            embedding_service=shared_embedder,
            vector_store=store,
            lexical_index_dir=lex_dir,
        )
        assert res["success"] is True
        assert res["retrieval_mode"] == mode
        assert res["results"][0]["file_name"] == "exceptions.txt"

    # If BM25 branch fails, hybrid gracefully falls back to dense results
    with patch(
        "src.retrieval.hybrid_retriever.retrieve_bm25_chunks",
        return_value={"success": False, "results": [], "error": "BM25 corrupted"},
    ):
        fb = retrieve_hybrid_chunks(
            "government ID",
            mode="hybrid",
            embedding_service=shared_embedder,
            vector_store=store,
            lexical_index_dir=lex_dir,
        )
    assert fb["success"] is True
    assert fb["results"][0]["file_name"] == "policy.txt"
    assert any("Lexical retrieval unavailable" in w for w in fb["warnings"])
