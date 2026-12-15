from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.retrieval.hybrid_retriever import retrieve_hybrid_chunks
from src.retrieval.lexical_retriever import retrieve_bm25_chunks
from src.retrieval.retriever import build_citations, retrieve_relevant_chunks
from src.services.document_classification_service import save_classification_review
from src.services.document_version_service import create_document_version
from src.services.library_service import upload_and_index_file
from src.services.source_preview_service import build_txt_preview, resolve_source_file


def test_classification_filters_and_version_aware_citations(tmp_path):
    m_path = tmp_path / "lib.json"
    w_path = tmp_path / "ws.json"
    up_dir = tmp_path / "uploads"
    ver_dir = tmp_path / "versions"
    va_dir = tmp_path / "va"
    lex_dir = tmp_path / "lex"
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="cls_flt_test")
    embedder = EmbeddingService()

    u1 = upload_and_index_file(
        "spec.txt",
        b"OAuth2 token endpoint specification for Version One.",
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_manifest_path=w_path,
    )
    u2 = upload_and_index_file(
        "memo.txt",
        b"OAuth2 team meeting notes and sprint schedule.",
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_manifest_path=w_path,
    )
    save_classification_review(
        u1["file_id"],
        action="manual",
        document_type="Specification",
        topics=["Security", "OAuth2"],
        tags=["auth", "oauth2"],
        manifest_path=m_path,
        vector_store=store,
        lexical_index_dir=lex_dir,
    )
    save_classification_review(
        u2["file_id"],
        action="manual",
        document_type="Other",
        topics=["Meetings"],
        tags=["sprint"],
        manifest_path=m_path,
        vector_store=store,
        lexical_index_dir=lex_dir,
    )

    # Classification filters work identically across dense, BM25S, and hybrid
    flt = {"document_type": "Specification", "topic": "Security", "tag": "oauth2"}
    d_res = retrieve_relevant_chunks("OAuth2", embedding_service=embedder, vector_store=store, metadata_filters=flt)
    b_res = retrieve_bm25_chunks("OAuth2", vector_store=store, index_dir=lex_dir, metadata_filters=flt)
    h_res = retrieve_hybrid_chunks(
        "OAuth2",
        mode="hybrid",
        embedding_service=embedder,
        vector_store=store,
        lexical_index_dir=lex_dir,
        rerank=False,
        query_refinement=False,
        metadata_filters=flt,
    )
    assert len(d_res["results"]) == 1 and d_res["results"][0]["file_id"] == u1["file_id"]
    assert len(b_res["results"]) == 1 and b_res["results"][0]["file_id"] == u1["file_id"]
    assert len(h_res["results"]) == 1 and h_res["results"][0]["file_id"] == u1["file_id"]

    # Create v2 of spec.txt and verify version-aware citations resolve historical v1 vs current v2
    v2 = create_document_version(
        u1["file_id"],
        "spec.txt",
        b"OAuth2 token endpoint specification for Version Two.",
        embedding_service=embedder,
        vector_store=store,
        versions_dir=ver_dir,
        manifest_path=m_path,
        lexical_index_dir=lex_dir,
    )
    cites_v2 = build_citations(
        retrieve_relevant_chunks("Version Two", embedding_service=embedder, vector_store=store)["results"]
    )
    assert cites_v2[0]["version_id"] == v2["version_id"]

    res_v1 = resolve_source_file(
        {"file_id": u1["file_id"], "version_id": "v1_initial", "file_name": "spec.txt"},
        upload_dir=up_dir,
        manifest_path=m_path,
        versions_dir=ver_dir,
    )
    res_v2 = resolve_source_file(
        cites_v2[0],
        upload_dir=up_dir,
        manifest_path=m_path,
        versions_dir=ver_dir,
    )
    assert res_v1["is_historical_version"] is True
    assert res_v2["is_historical_version"] is False
    assert res_v1["version_key"] != res_v2["version_key"]
    assert "Version One" in build_txt_preview(res_v1["file_path"])["full_text"]
    assert "Version Two" in build_txt_preview(res_v2["file_path"])["full_text"]
