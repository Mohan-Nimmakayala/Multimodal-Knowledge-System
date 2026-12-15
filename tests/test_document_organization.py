from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.retrieval.lexical_retriever import retrieve_bm25_chunks
from src.services.collection_service import (
    create_collection,
    get_document_ownership,
    move_document,
)
from src.services.library_service import (
    list_library,
    reprocess_document,
    reset_library,
    upload_and_index_file,
)
from src.services.source_preview_service import resolve_source_file
from src.services.workspace_service import (
    DEFAULT_COLLECTION_ID,
    DEFAULT_WORKSPACE_ID,
    create_workspace,
    list_workspaces,
)


def test_upload_duplicate_scope_move_reprocess_and_reset(tmp_path):
    w_path = tmp_path / "ws.json"
    m_path = tmp_path / "lib.json"
    up_dir = tmp_path / "uploads"
    va_dir = tmp_path / "va"
    lex_dir = tmp_path / "lex"
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="org_test")
    embedder = EmbeddingService()

    ws_a = create_workspace("Work", manifest_path=w_path)["workspace"]["workspace_id"]
    col_a = create_collection(ws_a, "Docs", manifest_path=w_path)["collection"]["collection_id"]

    payload = b"Identical technical document about Kubernetes scheduling."
    # Same bytes allowed in Default and in Work/Docs; duplicate blocked within Work/Docs
    u1 = upload_and_index_file(
        "k8s.txt",
        payload,
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_id=DEFAULT_WORKSPACE_ID,
        collection_id=DEFAULT_COLLECTION_ID,
        workspace_manifest_path=w_path,
    )
    u2 = upload_and_index_file(
        "k8s.txt",
        payload,
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_id=ws_a,
        collection_id=col_a,
        workspace_manifest_path=w_path,
    )
    u2_dup = upload_and_index_file(
        "k8s.txt",
        payload,
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_id=ws_a,
        collection_id=col_a,
        workspace_manifest_path=w_path,
    )
    assert u1["success"] and u1["status"] == "indexed"
    assert u2["success"] and u2["status"] == "indexed"
    assert u1["file_id"] != u2["file_id"]
    assert u2_dup["status"] == "already_exists"

    # Move u1 from Default -> Work/Docs
    mv = move_document(
        u1["file_id"],
        target_workspace_id=ws_a,
        target_collection_id=col_a,
        vector_store=store,
        library_manifest_path=m_path,
        workspace_manifest_path=w_path,
        lexical_index_dir=lex_dir,
    )
    assert mv["success"] is True
    assert get_document_ownership(u1["file_id"], m_path)["collection_id"] == col_a
    assert len(list_library(store, m_path, workspace_id=DEFAULT_WORKSPACE_ID)["documents"]) == 0
    assert len(list_library(store, m_path, workspace_id=ws_a, collection_id=col_a)["documents"]) == 2

    # BM25S reflects moved ownership & source preview still resolves by file_id
    bm_def = retrieve_bm25_chunks("Kubernetes", vector_store=store, index_dir=lex_dir, workspace_id=DEFAULT_WORKSPACE_ID)
    bm_work = retrieve_bm25_chunks("Kubernetes", vector_store=store, index_dir=lex_dir, workspace_id=ws_a)
    assert bm_def["results"] == []
    assert len(bm_work["results"]) == 2
    assert resolve_source_file({"file_id": u1["file_id"], "file_name": "k8s.txt"}, upload_dir=up_dir, manifest_path=m_path)["success"] is True

    # Reprocess preserves ownership
    rep = reprocess_document(
        u1["file_id"],
        embedding_service=embedder,
        vector_store=store,
        manifest_path=m_path,
        lexical_index_dir=lex_dir,
    )
    assert rep["success"] is True
    assert get_document_ownership(u1["file_id"], m_path)["collection_id"] == col_a

    # Reset clears vectors & docs while preserving workspace registry
    rst = reset_library(
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
    )
    assert rst["success"] is True
    assert store.count() == 0
    assert len(list_workspaces(w_path)) == 2
