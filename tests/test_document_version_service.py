import pytest

from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.retrieval.hybrid_retriever import retrieve_hybrid_chunks
from src.retrieval.lexical_retriever import retrieve_bm25_chunks
from src.retrieval.retriever import retrieve_relevant_chunks
from src.services.document_version_service import (
    create_document_version,
    get_current_version,
    get_document_versions,
    restore_document_version,
)
from src.services.library_service import remove_document, upload_and_index_file


@pytest.fixture(scope="module")
def s15_embedder():
    return EmbeddingService()


def test_version_lifecycle_exclusion_restore_and_delete(tmp_path, s15_embedder):
    m_path = tmp_path / "lib.json"
    w_path = tmp_path / "ws.json"
    up_dir = tmp_path / "uploads"
    ver_dir = tmp_path / "versions"
    va_dir = tmp_path / "va"
    lex_dir = tmp_path / "lex"
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="ver_test")

    up = upload_and_index_file(
        "policy.txt",
        b"Remote work allowance is $500 per year in Version One.",
        embedding_service=s15_embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_manifest_path=w_path,
    )
    assert up["success"] is True
    fid = up["file_id"]

    # Duplicate content does not create a new version
    dup = create_document_version(
        fid,
        "policy.txt",
        b"Remote work allowance is $500 per year in Version One.",
        embedding_service=s15_embedder,
        vector_store=store,
        versions_dir=ver_dir,
        manifest_path=m_path,
        lexical_index_dir=lex_dir,
    )
    assert dup["status"] == "unchanged"

    # Replace with Version 2
    v2 = create_document_version(
        fid,
        "policy.txt",
        b"Remote work allowance is $950 per year in Version Two.",
        change_description="Increased allowance",
        embedding_service=s15_embedder,
        vector_store=store,
        versions_dir=ver_dir,
        manifest_path=m_path,
        lexical_index_dir=lex_dir,
    )
    assert v2["success"] is True and v2["version_number"] == 2
    v2_id = v2["version_id"]
    assert get_current_version(fid, m_path)["version_id"] == v2_id
    assert len(get_document_versions(fid, m_path)) == 2

    # Historical V1 ("$500", "Version One") must NOT appear in dense, BM25S, or hybrid
    d_old = retrieve_relevant_chunks("Version One $500", embedding_service=s15_embedder, vector_store=store)
    assert all("Version One" not in r["content"] for r in d_old["results"])
    b_old = retrieve_bm25_chunks("500", vector_store=store, index_dir=lex_dir)
    assert b_old["results"] == []

    # Current V2 ("$950", "Version Two") IS retrieved
    h_cur = retrieve_hybrid_chunks(
        "What is the remote work allowance?",
        mode="hybrid",
        embedding_service=s15_embedder,
        vector_store=store,
        lexical_index_dir=lex_dir,
        rerank=False,
        query_refinement=False,
    )
    assert any("950" in r["content"] and r.get("version_id") == v2_id for r in h_cur["results"])

    # Failed version creation preserves V2 active
    fail_v3 = create_document_version(
        fid,
        "policy.txt",
        b"",
        embedding_service=s15_embedder,
        vector_store=store,
        versions_dir=ver_dir,
        manifest_path=m_path,
        lexical_index_dir=lex_dir,
    )
    assert fail_v3["success"] is False
    assert get_current_version(fid, m_path)["version_id"] == v2_id

    # Restore V1 without destroying V2 history
    rest = restore_document_version(
        fid,
        "v1_initial",
        embedding_service=s15_embedder,
        vector_store=store,
        manifest_path=m_path,
        lexical_index_dir=lex_dir,
    )
    assert rest["success"] is True
    assert get_current_version(fid, m_path)["version_id"] == "v1_initial"
    assert len(get_document_versions(fid, m_path)) == 2
    b_rest = retrieve_bm25_chunks("500", vector_store=store, index_dir=lex_dir)
    assert len(b_rest["results"]) == 1 and b_rest["results"][0]["version_id"] == "v1_initial"

    # Delete removes all versions
    rem = remove_document(
        fid,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
    )
    assert rem["success"] is True
    assert store.count() == 0
