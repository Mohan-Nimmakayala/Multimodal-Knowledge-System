import pytest

from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.retrieval.hybrid_retriever import retrieve_hybrid_chunks
from src.retrieval.lexical_retriever import retrieve_bm25_chunks
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.retriever import retrieve_relevant_chunks
from src.services.collection_service import create_collection
from src.services.library_service import upload_and_index_file
from src.services.question_service import answer_question
from src.services.workspace_service import create_workspace


class _MockReranker:
    def predict(self, pairs, batch_size=16):
        return [float(len(p)) for _, p in pairs]


@pytest.fixture(scope="module")
def s14_embedder():
    return EmbeddingService()


def test_scoped_dense_bm25_hybrid_and_metadata_filters(tmp_path, s14_embedder):
    w_path = tmp_path / "ws.json"
    m_path = tmp_path / "lib.json"
    up_dir = tmp_path / "uploads"
    va_dir = tmp_path / "va"
    lex_dir = tmp_path / "lex"
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="scope_test")

    ws_a = create_workspace("Workspace A", manifest_path=w_path)["workspace"]["workspace_id"]
    ws_b = create_workspace("Workspace B", manifest_path=w_path)["workspace"]["workspace_id"]
    col_a1 = create_collection(ws_a, "Java Notes", manifest_path=w_path)["collection"]["collection_id"]
    col_a2 = create_collection(ws_a, "Python Notes", manifest_path=w_path)["collection"]["collection_id"]
    col_b1 = create_collection(ws_b, "Private Work", manifest_path=w_path)["collection"]["collection_id"]
    col_empty = create_collection(ws_a, "Empty Collection", manifest_path=w_path)["collection"]["collection_id"]

    up_a1 = upload_and_index_file(
        "java.txt",
        b"# Java Collections\n\nHashMap uses buckets.\n\n| Class | Ordering |\n|---|---|\n| LinkedHashMap | Insertion |\n",
        embedding_service=s14_embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_id=ws_a,
        collection_id=col_a1,
        workspace_manifest_path=w_path,
    )
    upload_and_index_file(
        "python.txt",
        b"# Python Async\n\nAsyncio event loops coordinate coroutines.\n",
        embedding_service=s14_embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_id=ws_a,
        collection_id=col_a2,
        workspace_manifest_path=w_path,
    )
    upload_and_index_file(
        "secret_b.txt",
        b"# Secret Workspace B\n\nConcurrentModificationException happens in Workspace B secret service.\n",
        embedding_service=s14_embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_id=ws_b,
        collection_id=col_b1,
        workspace_manifest_path=w_path,
    )

    # 1. Dense isolation: query for Workspace B term in Workspace A returns 0 Workspace B chunks
    d_a = retrieve_relevant_chunks(
        "ConcurrentModificationException secret service",
        embedding_service=s14_embedder,
        vector_store=store,
        workspace_id=ws_a,
    )
    assert all(r.get("workspace_id") == ws_a for r in d_a["results"])

    # 2. BM25S isolation: pre-filtered before top-k
    b_a = retrieve_bm25_chunks(
        "ConcurrentModificationException",
        vector_store=store,
        index_dir=lex_dir,
        workspace_id=ws_a,
    )
    assert b_a["results"] == []
    b_b = retrieve_bm25_chunks(
        "ConcurrentModificationException",
        vector_store=store,
        index_dir=lex_dir,
        workspace_id=ws_b,
    )
    assert len(b_b["results"]) == 1 and b_b["results"][0]["workspace_id"] == ws_b

    # 3. Workspace-wide vs collection-specific hybrid + reranker + query refinement
    mock_rr = CrossEncoderReranker(model_loader=lambda m, l: _MockReranker())
    hyb_ws_a = retrieve_hybrid_chunks(
        "Compare LinkedHashMap and Asyncio event loops",
        mode="hybrid",
        embedding_service=s14_embedder,
        vector_store=store,
        lexical_index_dir=lex_dir,
        rerank=True,
        reranker=mock_rr,
        query_refinement=True,
        llm_refinement_caller=lambda q, qt: ["LinkedHashMap", "ConcurrentModificationException"],
        workspace_id=ws_a,
    )
    assert hyb_ws_a["success"] is True
    assert all(r.get("workspace_id") == ws_a for r in hyb_ws_a["results"])

    # Collection-specific: col_a1 cannot see col_a2
    hyb_col_a1 = retrieve_hybrid_chunks(
        "Asyncio event loops",
        mode="hybrid",
        embedding_service=s14_embedder,
        vector_store=store,
        lexical_index_dir=lex_dir,
        rerank=True,
        reranker=mock_rr,
        query_refinement=False,
        workspace_id=ws_a,
        collection_id=col_a1,
    )
    assert all(r.get("collection_id") == col_a1 for r in hyb_col_a1["results"])

    # Empty collection returns zero results without leaking
    qa_empty = answer_question(
        "HashMap",
        embedding_service=s14_embedder,
        vector_store=store,
        lexical_index_dir=lex_dir,
        rerank=False,
        query_refinement=False,
        workspace_id=ws_a,
        collection_id=col_empty,
    )
    assert qa_empty["retrieved_chunks"] == []
    assert qa_empty["answer_mode"] == "insufficient_evidence"

    # 4. Metadata filters (content_type=table, file_type=pdf empty)
    tbl_only = retrieve_hybrid_chunks(
        "LinkedHashMap",
        mode="hybrid",
        embedding_service=s14_embedder,
        vector_store=store,
        lexical_index_dir=lex_dir,
        rerank=False,
        query_refinement=False,
        workspace_id=ws_a,
        collection_id=col_a1,
        metadata_filters={"content_type": "table", "file_id": up_a1["file_id"]},
    )
    assert tbl_only["results"]
    assert all(r.get("content_type") == "table" for r in tbl_only["results"])

    pdf_empty = retrieve_hybrid_chunks(
        "LinkedHashMap",
        mode="hybrid",
        embedding_service=s14_embedder,
        vector_store=store,
        lexical_index_dir=lex_dir,
        rerank=False,
        query_refinement=False,
        workspace_id=ws_a,
        metadata_filters={"file_type": "pdf"},
    )
    assert pdf_empty["results"] == []
